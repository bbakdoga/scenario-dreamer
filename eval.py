import os 
import hydra
from omegaconf import OmegaConf
from models.scenario_dreamer_autoencoder import ScenarioDreamerAutoEncoder
from models.scenario_dreamer_ldm import ScenarioDreamerLDM
from metrics import Metrics

import torch
torch.set_float32_matmul_precision('medium')
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelSummary
from pytorch_lightning.strategies import DDPStrategy
from cfgs.config import CONFIG_PATH
from utils.train_helpers import set_latent_stats
import utils.sim_env_helpers as _sim_env_helpers


def _trainer_strategy(devices):
    """Use DDP only when we actually have multiple devices."""
    if isinstance(devices, int):
        return 'auto' if devices <= 1 else DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=True)
    if isinstance(devices, str):
        return 'auto'
    try:
        return 'auto' if len(devices) <= 1 else DDPStrategy(find_unused_parameters=True, gradient_as_bucket_view=True)
    except TypeError:
        return 'auto'


def _artifact_priority(name):
    """Prefer the smallest inference-friendly artifact when multiple exist."""
    if name == 'weights.pt':
        return 0
    if name == 'last.ckpt':
        return 1
    if name.endswith('.ckpt') and name.startswith('last'):
        return 2
    if name.endswith('.ckpt'):
        return 3
    return 4


def _find_preferred_model_artifact(save_dir):
    """Pick the best available checkpoint/weights file for inference."""
    candidates = []
    for name in os.listdir(save_dir):
        path = os.path.join(save_dir, name)
        if not os.path.isfile(path):
            continue
        if name == 'weights.pt' or name.endswith('.ckpt'):
            candidates.append((name, path))

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            _artifact_priority(item[0]),
            os.path.getsize(item[1]),
            item[0],
        )
    )
    return candidates[0][1]


def _copy_diffusion_weights_into_ema(model):
    """Keep eval-time EMA usable even when loading from plain weights."""
    if not hasattr(model, 'ema') or not hasattr(model.ema, 'shadow_params'):
        return
    for shadow_param, model_param in zip(model.ema.shadow_params, model.diff_model.parameters()):
        shadow_param.data.copy_(model_param.data)


def _load_ldm_for_eval(cfg, cfg_ae, model_path):
    """Load the LDM from the lightest available artifact for inference."""
    print("Loading model artifact: ", model_path)
    model = ScenarioDreamerLDM(cfg=cfg, cfg_ae=cfg_ae)
    payload = torch.load(model_path, map_location='cpu')
    state_dict = payload.get('state_dict', payload)

    # The autoencoder is already loaded from cfg.model.autoencoder_path inside the module.
    # Skipping duplicate AE weights keeps inference compatible with lightweight artifacts.
    filtered_state_dict = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith('autoencoder.')
    }
    missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)
    missing_keys = [key for key in missing_keys if not key.startswith('autoencoder.')]
    unexpected_keys = [key for key in unexpected_keys if not key.startswith('autoencoder.')]
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"Unexpected state dict mismatch when loading {model_path}. "
            f"Missing keys: {missing_keys[:10]}. Unexpected keys: {unexpected_keys[:10]}"
        )

    if 'ema_state_dict' in payload:
        model.ema.load_state_dict(payload['ema_state_dict'])
    else:
        _copy_diffusion_weights_into_ema(model)

    model.eval()
    model.autoencoder.eval()
    return model.to('cuda')


def _load_autoencoder_for_eval(cfg, model_path):
    """Load the autoencoder from the lightest available artifact for inference."""
    print("Loading model artifact: ", model_path)
    model = ScenarioDreamerAutoEncoder(cfg)
    payload = torch.load(model_path, map_location='cpu')
    state_dict = payload.get('state_dict', payload)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"Unexpected state dict mismatch when loading {model_path}. "
            f"Missing keys: {missing_keys[:10]}. Unexpected keys: {unexpected_keys[:10]}"
        )
    model.eval()
    return model


def generate_simulation_environments(cfg, cfg_ae, save_dir=None):
    """ Generate simulation environments using the Scenario Dreamer Latent Diffusion Model.
    
    This involves 1 step of initial scene generation followed by multiple steps of
    inpainting to extend the scenario until the desired route length is reached.
    Additional rule-based heuristics are applied to ensure scenario validity.
    """
    cfg = set_latent_stats(cfg)

    model_path = _find_preferred_model_artifact(save_dir)

    print(">>> cfg.eval.save_dir:", cfg.eval.save_dir)
    print(">>> cfg.eval.run_name:", cfg.eval.run_name)
    print(">>> Final save_dir:", save_dir)
    
    assert model_path is not None, "No checkpoint or weights.pt found in the save directory."

    model = _load_ldm_for_eval(cfg, cfg_ae, model_path)
    _sim_env_helpers.generate_simulation_environments(model, cfg, save_dir)


def eval_ldm(cfg, cfg_ae, save_dir=None):
    """ Evaluate the Scenario Dreamer Latent Diffusion Model."""
    if cfg.eval.mode == 'metrics':
        metric_evaluator = Metrics(cfg, cfg_ae)
        metric_evaluator.compute_metrics()
        return
    
    cfg = set_latent_stats(cfg)
    
    model_path = _find_preferred_model_artifact(save_dir)
    print(">>> cfg.eval.save_dir:", cfg.eval.save_dir)
    print(">>> cfg.eval.run_name:", cfg.eval.run_name)
    print(">>> Final save_dir:", save_dir)
    
    assert model_path is not None, "No checkpoint or weights.pt found in the save directory."
    
    # generate samples
    model = _load_ldm_for_eval(cfg, cfg_ae, model_path)
    model.generate(
        mode = cfg.eval.mode, # Scenario Dreamer supports multiple generation modes: initial_scene, lane_conditioned, and inpainting
        num_samples = cfg.eval.num_samples,
        batch_size = cfg.eval.batch_size,
        cache_samples = cfg.eval.cache_samples,
        visualize = cfg.eval.visualize,
        conditioning_path = cfg.eval.conditioning_path,
        cache_dir = os.path.join(save_dir, f'{cfg.eval.mode}_samples'),
        viz_dir = cfg.eval.viz_dir,
        save_wandb = False,
        return_samples=False,
    )



def eval_autoencoder(cfg, save_dir=None):
    """ Evaluate the Scenario Dreamer AutoEncoder model."""
    model_summary = ModelSummary(max_depth=-1)
    
    model_path = _find_preferred_model_artifact(save_dir)
    
    print(">>> cfg.eval.save_dir:", cfg.eval.save_dir)
    print(">>> cfg.eval.run_name:", cfg.eval.run_name)
    print(">>> Final save_dir:", save_dir)
    
    tester = pl.Trainer(accelerator='auto',
                         devices=1,
                         strategy=_trainer_strategy(1),
                         callbacks=[model_summary],
                         precision='32-true'
                        )

    assert model_path is not None, "No checkpoint or weights.pt found in the save directory."
    model = _load_autoencoder_for_eval(cfg, model_path)
    tester.test(model)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg):
    # need to track whether we are evaluating a nuplan or waymo model as 
    # nuplan predicts lane types (lane/green light/red light) and waymo does not
    dataset_name = cfg.dataset_name.name
    if cfg.model_name == 'autoencoder':
        model_name = cfg.model_name
        cfg = cfg.ae
        # not the cleanest solution, but need to track dataset name
        OmegaConf.set_struct(cfg, False)   # unlock to allow setting dataset name
        cfg.dataset_name = dataset_name
        OmegaConf.set_struct(cfg, True)    # relock
    else:
        model_name = cfg.model_name
        cfg_ae = cfg.ae
        cfg = cfg.ldm
        OmegaConf.set_struct(cfg, False)   # unlock to allow setting dataset name
        OmegaConf.set_struct(cfg_ae, False)
        cfg.dataset_name = dataset_name
        cfg_ae.dataset_name = dataset_name
        OmegaConf.set_struct(cfg, True)    # relock
        OmegaConf.set_struct(cfg_ae, True)
    
    pl.seed_everything(cfg.eval.seed, workers=True)

    # checkpoints loaded from here
    save_dir = os.path.join(cfg.eval.save_dir, cfg.eval.run_name)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    print(f"Evaluating Scenario Dreamer {model_name} trained on {cfg.dataset_name} dataset.")

    if model_name == 'autoencoder':
        eval_autoencoder(cfg, save_dir)
    elif model_name == 'ldm':
        if cfg.eval.mode == 'simulation_environments':
            generate_simulation_environments(cfg, cfg_ae, save_dir)
        else:
            eval_ldm(cfg, cfg_ae, save_dir) 


if __name__ == '__main__':
    main()
