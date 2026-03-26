import os 
import hydra

import torch
import shutil
torch.set_float32_matmul_precision('medium')
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint, ModelSummary
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.loggers import CSVLogger
try:
    from pytorch_lightning.loggers import TensorBoardLogger
except Exception:
    TensorBoardLogger = None
from cfgs.config import CONFIG_PATH
from hydra.utils import instantiate
from omegaconf import OmegaConf
from utils.train_helpers import cache_latent_stats, set_latent_stats


def _effective_max_epochs(train_cfg):
    """Avoid Lightning default max_epochs=1000 unintentionally capping max_steps.

    If a run is configured with max_steps but max_epochs is left unset (None),
    PyTorch Lightning will apply its default max_epochs=1000, which can cause
    training to stop far earlier than intended when there are few batches/epoch.
    """
    if train_cfg.max_steps is not None and train_cfg.max_epochs is None:
        return 10**9
    return train_cfg.max_epochs


def _build_loggers(cfg, save_dir: str):
    """Always write local metrics; optionally also log to Weights & Biases."""
    loggers = []

    # Local loggers (for later visualization without external services).
    if TensorBoardLogger is not None:
        loggers.append(TensorBoardLogger(save_dir=save_dir, name='tb'))
    loggers.append(CSVLogger(save_dir=save_dir, name='csv'))

    # Optional WandB logger.
    if cfg.train.track:
        loggers.append(
            WandbLogger(
                project=cfg.train.wandb_project,
                name=cfg.train.run_name,
                entity=cfg.train.wandb_entity,
                log_model=False,
                save_dir=save_dir,
            )
        )

    if len(loggers) == 1:
        return loggers[0]
    return loggers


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


class ExplicitLastCheckpoint(pl.Callback):
    """Write a usable last checkpoint during training, not only during teardown."""

    def __init__(self, save_dir: str):
        super().__init__()
        self.save_dir = save_dir

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        ckpt_path = os.path.join(self.save_dir, 'last.ckpt')
        trainer.save_checkpoint(ckpt_path, weights_only=True)


class LightweightWeightsCheckpoint(pl.Callback):
    """Write plain model weights that are cheaper to serialize than Lightning checkpoints."""

    def __init__(self, save_dir: str):
        super().__init__()
        self.save_dir = save_dir

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        weights_path = os.path.join(self.save_dir, 'weights.pt')
        tmp_path = weights_path + '.tmp'
        payload = {
            'state_dict': pl_module.state_dict(),
            'epoch': trainer.current_epoch,
            'global_step': trainer.global_step,
        }
        torch.save(payload, tmp_path)
        os.replace(tmp_path, weights_path)


def train_ctrl_sim(cfg, save_dir=None):
    from models.ctrl_sim import CtRLSim
    datamodule = instantiate(cfg.datamodule, dataset_cfg=cfg.dataset)

    monitor = 'val_loss'
    model_checkpoint = ModelCheckpoint(monitor='val_loss', save_last=True, every_n_epochs=1, save_top_k=15, dirpath=save_dir)

    explicit_last_checkpoint = ExplicitLastCheckpoint(save_dir)
    lightweight_weights_checkpoint = LightweightWeightsCheckpoint(save_dir)
    lr_monitor = LearningRateMonitor(logging_interval='step')
    model_summary = ModelSummary(max_depth=-1)
    logger = _build_loggers(cfg, save_dir)

    # resume training
    files_in_save_dir = os.listdir(save_dir)
    ckpt_path = None
    effective_max_epochs = _effective_max_epochs(cfg.train)
    for file in files_in_save_dir:
        if file.endswith('.ckpt') and 'last' in file:
            ckpt_path = os.path.join(save_dir, file)
            backup_ckpt_path = os.path.join(save_dir, 'backup.ckpt')
            dummy = torch.load(ckpt_path, map_location='cpu')
            print("Successfully loaded last.ckpt")
            shutil.copyfile(ckpt_path, backup_ckpt_path)

            ckpt_epoch = dummy.get("epoch")
            ckpt_step = dummy.get("global_step")
            should_resume = True
            if effective_max_epochs is not None and ckpt_epoch is not None and ckpt_epoch >= effective_max_epochs:
                print(
                    f"Checkpoint epoch={ckpt_epoch} but max_epochs={effective_max_epochs}. "
                    "Skipping resume (set a higher max_epochs or change run_name to resume)."
                )
                should_resume = False
            if cfg.train.max_steps is not None and ckpt_step is not None and ckpt_step >= cfg.train.max_steps:
                print(
                    f"Checkpoint global_step={ckpt_step} but max_steps={cfg.train.max_steps}. "
                    "Skipping resume (set a higher max_steps or change run_name to resume)."
                )
                should_resume = False

            if should_resume:
                print("Resuming from checkpoint: ", ckpt_path)
            else:
                ckpt_path = None
            del dummy
    
    trainer = pl.Trainer(accelerator=cfg.train.accelerator,
                         devices=cfg.train.devices,
                         strategy=_trainer_strategy(cfg.train.devices),
                         callbacks=[model_summary, model_checkpoint, explicit_last_checkpoint, lightweight_weights_checkpoint, lr_monitor],
                         max_steps=cfg.train.max_steps,
                         max_epochs=effective_max_epochs,
                         log_every_n_steps=getattr(cfg.train, 'log_every_n_steps', 50),
                         check_val_every_n_epoch=cfg.train.check_val_every_n_epoch,
                         precision=cfg.train.precision,
                         limit_train_batches=cfg.train.limit_train_batches, # train on smaller dataset
                         limit_val_batches=cfg.train.limit_val_batches,
                         gradient_clip_val=cfg.train.gradient_clip_val,
                         logger=logger
                        )
    model = CtRLSim(cfg)
    trainer.fit(model, datamodule, ckpt_path=ckpt_path)


def train_ldm(cfg, cfg_ae, save_dir=None):
    from models.scenario_dreamer_ldm import ScenarioDreamerLDM
    """ Train the Scenario Dreamer Latent Diffusion Model."""
    # check if latent stats are cached, if not, compute them
    if not os.path.exists(cfg.dataset.latent_stats_path):
        cache_latent_stats(cfg)
    cfg = set_latent_stats(cfg)

    datamodule = instantiate(cfg.datamodule, dataset_cfg=cfg.dataset)
    
    monitor = 'val_loss'
    if cfg.train.save_top_k > 0:
        model_checkpoint = ModelCheckpoint(monitor=monitor, save_last=True, save_top_k=cfg.train.save_top_k, dirpath=save_dir)
    else:
        # we always track the last epoch checkpoint for evaluation or resume training.   
        model_checkpoint = ModelCheckpoint(filename='model', save_last=True, save_top_k=cfg.train.save_top_k, dirpath=save_dir)
    
    explicit_last_checkpoint = ExplicitLastCheckpoint(save_dir)
    lightweight_weights_checkpoint = LightweightWeightsCheckpoint(save_dir)
    lr_monitor = LearningRateMonitor(logging_interval='step')
    model_summary = ModelSummary(max_depth=-1)
    logger = _build_loggers(cfg, save_dir)
    
    # resume training
    files_in_save_dir = os.listdir(save_dir)
    ckpt_path = None
    effective_max_epochs = _effective_max_epochs(cfg.train)
    for file in files_in_save_dir:
        if file.endswith('.ckpt') and 'last' in file:
            ckpt_path = os.path.join(save_dir, file)
            backup_ckpt_path = os.path.join(save_dir, 'backup.ckpt')
            dummy = torch.load(ckpt_path, map_location='cpu')
            print("Successfully loaded last.ckpt")
            shutil.copyfile(ckpt_path, backup_ckpt_path)
            ckpt_epoch = dummy.get("epoch")
            ckpt_step = dummy.get("global_step")
            should_resume = True
            if effective_max_epochs is not None and ckpt_epoch is not None and ckpt_epoch >= effective_max_epochs:
                print(
                    f"Checkpoint epoch={ckpt_epoch} but max_epochs={effective_max_epochs}. "
                    "Skipping resume (set a higher max_epochs or change run_name to resume)."
                )
                should_resume = False
            if cfg.train.max_steps is not None and ckpt_step is not None and ckpt_step >= cfg.train.max_steps:
                print(
                    f"Checkpoint global_step={ckpt_step} but max_steps={cfg.train.max_steps}. "
                    "Skipping resume (set a higher max_steps or change run_name to resume)."
                )
                should_resume = False

            if should_resume:
                print("Resuming from checkpoint: ", ckpt_path)
            else:
                ckpt_path = None
            del dummy
    
    trainer = pl.Trainer(accelerator=cfg.train.accelerator,
                         devices=cfg.train.devices,
                         strategy=_trainer_strategy(cfg.train.devices),
                         callbacks=[model_summary, model_checkpoint, explicit_last_checkpoint, lightweight_weights_checkpoint, lr_monitor],
                         max_steps=cfg.train.max_steps,
                         max_epochs=effective_max_epochs,
                         log_every_n_steps=getattr(cfg.train, 'log_every_n_steps', 50),
                         check_val_every_n_epoch=cfg.train.check_val_every_n_epoch,
                         precision=cfg.train.precision,
                         limit_train_batches=cfg.train.limit_train_batches,
                         limit_val_batches=cfg.train.limit_val_batches,
                         gradient_clip_val=cfg.train.gradient_clip_val,
                         logger=logger
                        )
    
    # hack to avoid gpu memory issues when loading from checkpoint
    if ckpt_path is not None:
        model = ScenarioDreamerLDM.load_from_checkpoint(ckpt_path, cfg=cfg, cfg_ae=cfg_ae, map_location='cpu')
    else:
        model = ScenarioDreamerLDM(cfg=cfg, cfg_ae=cfg_ae)
    trainer.fit(model, datamodule, ckpt_path=ckpt_path)


def train_autoencoder(cfg, save_dir=None):
    from models.scenario_dreamer_autoencoder import ScenarioDreamerAutoEncoder
    """ Train the Scenario Dreamer AutoEncoder model."""
    datamodule = instantiate(cfg.datamodule, dataset_cfg=cfg.dataset)

    model = ScenarioDreamerAutoEncoder(cfg)
    # We always track a last checkpoint for evaluation/resume training.
    # If validation is disabled (limit_val_batches=0), ensure we still write checkpoints
    # by saving on train epoch end.
    ckpt_every_n_train_steps = getattr(cfg.train, 'ckpt_every_n_train_steps', None)
    checkpoint_kwargs = {}
    if ckpt_every_n_train_steps is None:
        checkpoint_kwargs['every_n_epochs'] = 1
    else:
        checkpoint_kwargs['every_n_train_steps'] = ckpt_every_n_train_steps

    model_checkpoint = ModelCheckpoint(
        filename='model',
        save_last=True,
        save_top_k=0,
        save_weights_only=True,
        dirpath=save_dir,
        save_on_train_epoch_end=True,
        **checkpoint_kwargs,
    )
    
    explicit_last_checkpoint = ExplicitLastCheckpoint(save_dir)
    lightweight_weights_checkpoint = LightweightWeightsCheckpoint(save_dir)
    lr_monitor = LearningRateMonitor(logging_interval='step')
    model_summary = ModelSummary(max_depth=-1)
    logger = _build_loggers(cfg, save_dir)
    
    # resume training
    files_in_save_dir = os.listdir(save_dir)
    ckpt_path = None
    effective_max_epochs = _effective_max_epochs(cfg.train)
    for file in files_in_save_dir:
        if file.endswith('.ckpt') and 'last' in file:
            ckpt_path = os.path.join(save_dir, file)
            backup_ckpt_path = os.path.join(save_dir, 'backup.ckpt')
            dummy = torch.load(ckpt_path, map_location='cpu')  # validate ckpt and inspect metadata
            print("Successfully loaded last.ckpt")
            shutil.copyfile(ckpt_path, backup_ckpt_path)

            ckpt_epoch = dummy.get("epoch")
            ckpt_step = dummy.get("global_step")
            should_resume = True
            if effective_max_epochs is not None and ckpt_epoch is not None and ckpt_epoch >= effective_max_epochs:
                print(
                    f"Checkpoint epoch={ckpt_epoch} but max_epochs={effective_max_epochs}. "
                    "Skipping resume (set a higher max_epochs or change run_name to resume)."
                )
                should_resume = False
            if cfg.train.max_steps is not None and ckpt_step is not None and ckpt_step >= cfg.train.max_steps:
                print(
                    f"Checkpoint global_step={ckpt_step} but max_steps={cfg.train.max_steps}. "
                    "Skipping resume (set a higher max_steps or change run_name to resume)."
                )
                should_resume = False
            if "optimizer_states" not in dummy:
                print(
                    "Checkpoint does not contain optimizer state. "
                    "Skipping resume and starting a fresh training run in this save_dir."
                )
                should_resume = False

            if should_resume:
                print("Resuming from checkpoint: ", ckpt_path)
            else:
                ckpt_path = None
            del dummy
    
    trainer = pl.Trainer(accelerator=cfg.train.accelerator,
                         devices=cfg.train.devices,
                         strategy=_trainer_strategy(cfg.train.devices),
                         callbacks=[model_summary, model_checkpoint, explicit_last_checkpoint, lightweight_weights_checkpoint, lr_monitor],
                         max_steps=cfg.train.max_steps,
                         max_epochs=effective_max_epochs,
                         log_every_n_steps=getattr(cfg.train, 'log_every_n_steps', 50),
                         check_val_every_n_epoch=cfg.train.check_val_every_n_epoch,
                         precision=cfg.train.precision,
                         limit_train_batches=cfg.train.limit_train_batches,
                         limit_val_batches=cfg.train.limit_val_batches,
                         gradient_clip_val=cfg.train.gradient_clip_val,
                         logger=logger
                        )
    
    trainer.fit(model, datamodule, ckpt_path=ckpt_path)

    # Some interactive runs reached the end of training but were killed before
    # Lightning flushed a usable checkpoint. Write one explicitly as a fallback.
    explicit_last_ckpt = os.path.join(save_dir, 'last.ckpt')
    if not os.path.exists(explicit_last_ckpt):
        print(f"No checkpoint found after fit; writing fallback checkpoint to {explicit_last_ckpt}")
        trainer.save_checkpoint(explicit_last_ckpt, weights_only=True)
    explicit_weights_path = os.path.join(save_dir, 'weights.pt')
    if not os.path.exists(explicit_weights_path):
        print(f"No lightweight weights found after fit; writing fallback weights to {explicit_weights_path}")
        torch.save({'state_dict': model.state_dict()}, explicit_weights_path)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg):
    # need to track whether we are training a nuplan or waymo model as 
    # nuplan predicts lane types (lane/green light/red light) and waymo does not
    dataset_name = cfg.dataset_name.name
    if cfg.model_name == 'autoencoder':
        model_name = cfg.model_name
        cfg = cfg.ae
        # not the cleanest solution, but need to track dataset name
        OmegaConf.set_struct(cfg, False)   # unlock to allow setting dataset name
        cfg.dataset_name = dataset_name
        OmegaConf.set_struct(cfg, True)    # relock
    elif cfg.model_name == 'ldm':
        model_name = cfg.model_name
        cfg_ae = cfg.ae
        cfg = cfg.ldm
        OmegaConf.set_struct(cfg, False)   # unlock to allow setting dataset name
        OmegaConf.set_struct(cfg_ae, False)
        cfg.dataset_name = dataset_name
        cfg_ae.dataset_name = dataset_name
        OmegaConf.set_struct(cfg, True)    # relock
        OmegaConf.set_struct(cfg_ae, True)
    else:
        model_name = cfg.model_name
        cfg = cfg.ctrl_sim
        OmegaConf.set_struct(cfg, False)
        cfg.dataset_name = dataset_name
        OmegaConf.set_struct(cfg, True)
    
    pl.seed_everything(cfg.train.seed, workers=True)

    # checkpoints saved here
    save_dir = os.path.join(cfg.train.save_dir, cfg.train.run_name)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    
    if model_name == 'autoencoder':
        train_autoencoder(cfg, save_dir)
    elif model_name == 'ldm':
        train_ldm(cfg, cfg_ae, save_dir) 
    elif model_name == 'ctrl_sim':
        train_ctrl_sim(cfg, save_dir)

if __name__ == '__main__':
    main()
