import math
import os

# --- GPU CONFIGURATION ---
# We hide GPUs from this script because it uses TensorFlow only for 
# data loading (CPU work). We don't want it hogging GPU memory 
# that is needed for the actual model training.
os.environ["CUDA_VISIBLE_DEVICES"] = ""    
import copy
import pickle
import hydra
from tqdm import tqdm
from omegaconf import OmegaConf

import numpy as np
import tensorflow as tf
import multiprocessing as mp

from waymo_open_dataset.protos import scenario_pb2
from google.protobuf.json_format import MessageToDict
from cfgs.config import CONFIG_PATH

# --- CONSTANTS ---
# A large negative number used to represent invalid or missing data points
ERR_VAL = -1e4

# Mapping Waymo's integer object types to human-readable strings
_WAYMO_OBJECT_STR = {
    'TYPE_UNSET': "unset",
    'TYPE_VEHICLE': "vehicle",
    'TYPE_PEDESTRIAN': "pedestrian",
    'TYPE_CYCLIST': "cyclist",
    'TYPE_OTHER': "other",
}

# --- GEOMETRY HELPER FUNCTIONS ---

def poly_gon_and_line(poly_dict):
    """
    Converts a dictionary or list of points (x, y, z) into a NumPy array.
    Used for processing lane polylines and polygon shapes.
    """
    plg_xyz = []

    if type(poly_dict) == list:
        for plg in poly_dict:
            plg_xyz += [[plg['x'],plg['y'],plg['z']]]
    else:
        plg_xyz = [poly_dict['x'],poly_dict['y'],poly_dict['z']]

    plg_xyz = np.array(plg_xyz)

    return plg_xyz


def road_info_except_lane(x_list, road_keys):
    """
    Extracts non-lane map features like crosswalks, stop signs, and road edges.
    """
    output = {}
    output['id'] = []
    
    key_x = list(x_list[0].keys())[1]
    keys = road_keys[key_x]
    for key in keys:
        output[key] = []

    for x in x_list:
        output['id'] += [x['id']]
        for key in keys:
            if key in list(x[key_x].keys()):
                # 'p' usually denotes 'polyline' or 'polygon' keys
                if key[0] == 'p':
                    output[key] += [poly_gon_and_line(x[key_x][key])]
                else:
                    output[key] += [x[key_x][key]]
            else:
                output[key] += [None]
    
    return output


def road_info_lane(x_dict):
    """
    Extracts lane geometry (polylines) and ID information from the raw map data.
    """
    lanes = dict()

    for ln in x_dict:
        
        ln_info = dict()
        ln_id = ln['id']

        for key in ln['lane'].keys():
            if key[0] == 'p':
                ln_info[key] = poly_gon_and_line(ln['lane']['polyline'])
            else:
                ln_info[key] = ln['lane'][key]

        lanes[ln_id] = ln_info
    
    return lanes


# --- GRAPH TOPOLOGY CONSTRUCTION ---

def get_lane_pairs(engage_lanes):
    """
    Builds the connectivity graph of the road network.
    Determines which lanes connect to which (Predecessors, Successors)
    and which lanes are adjacent (Left/Right Neighbors).
    """
    lane_ids = list(engage_lanes.keys())
    pre_pairs, suc_pairs = {}, {}
    left_pairs, right_pairs = {}, {}

    for i, lane_id in enumerate(lane_ids):

        lane = engage_lanes[lane_id]

        # Find Predecessors (Entry Lanes)
        if 'entryLanes' in lane.keys():
            for eL in lane['entryLanes']:
                if eL in lane_ids:
                    if int(lane_id) in pre_pairs:
                        pre_pairs[int(lane_id)].append(int(eL))
                    else:
                        pre_pairs[int(lane_id)] = [int(eL)]
        
        # Find Successors (Exit Lanes)
        if 'exitLanes' in lane.keys():
            for eL in lane['exitLanes']:
                if eL in lane_ids:
                    if int(lane_id) in suc_pairs:
                        suc_pairs[int(lane_id)].append(int(eL))
                    else:
                        suc_pairs[int(lane_id)] = [int(eL)]

        # Find Left Neighbors
        if 'leftNeighbors' in lane.keys():
            for left in lane['leftNeighbors']:
                left = left['featureId']
                if left in lane_ids:
                    if int(lane_id) in left_pairs:
                        left_pairs[int(lane_id)].append(int(left))
                    else:
                        left_pairs[int(lane_id)] = [int(left)]

        # Find Right Neighbors
        if 'rightNeighbors' in lane.keys():
            for right in lane['rightNeighbors']:
                right = right['featureId']
                if right in lane_ids:
                    if int(lane_id) in right_pairs:
                        right_pairs[int(lane_id)].append(int(right))
                    else:
                        right_pairs[int(lane_id)] = [int(right)]

    return pre_pairs, suc_pairs, left_pairs, right_pairs

def get_engage_lanes(data):
    """
    Filters out invalid or too-short lanes (less than 2 points) 
    to ensure the graph only contains usable geometry.
    """
    lanes = data['road_info']['lane']
    engage_lanes = dict()
    lane_ids = list(lanes.keys())

    for id in lane_ids:
        lane = lanes[id]
        if len(lane['polyline']) < 2: # rule out those 1 point lane
            continue
        else:
            lane = copy.deepcopy(lane)
            engage_lanes[id] = lane
            
    return engage_lanes

def get_lane_graph(data):
    """
    Wrapper function that coordinates the extraction of the lane graph topology.
    """
    engage_lanes = get_engage_lanes(data)
    pre_pairs, suc_pairs, left_pairs, right_pairs = get_lane_pairs(engage_lanes)
    graph = dict()

    graph['pre_pairs'] = pre_pairs   
    graph['suc_pairs'] = suc_pairs
    graph['left_pairs'] = left_pairs
    graph['right_pairs'] = right_pairs  

    return graph


def process_lanegraph(data):
    """
    The final step in map processing. It consolidates lanes, edges, crosswalks, 
    and stop signs into a single dictionary optimized for the model.
    """
    lanes = {}
    pre_pairs = {}
    suc_pairs = {}
    left_pairs = {}
    right_pairs = {}
    
    # Process Lanes and ignore undefined types or bike lanes
    for lane_id in data['road_info']['lane']:
        lane_type = data['road_info']['lane'][lane_id]['type']
        if lane_type == 'TYPE_UNDEFINED' or lane_type == 'TYPE_BIKE_LANE':
            continue
        
        my_lane = data['road_info']['lane'][lane_id]['polyline']
        lanes[int(lane_id)] = my_lane[:, :2] # Keep only X, Y (drop Z)
        
        # Copy connectivity info if it exists for this lane
        if int(lane_id) in data['graph']['pre_pairs'].keys():
            pre_pairs[int(lane_id)] = data['graph']['pre_pairs'][int(lane_id)]
        if int(lane_id) in data['graph']['suc_pairs'].keys():
            suc_pairs[int(lane_id)] = data['graph']['suc_pairs'][int(lane_id)]
        if int(lane_id) in data['graph']['left_pairs'].keys():
            left_pairs[int(lane_id)] = data['graph']['left_pairs'][int(lane_id)]
        if int(lane_id) in data['graph']['right_pairs'].keys():
            right_pairs[int(lane_id)] = data['graph']['right_pairs'][int(lane_id)]

    # Process Static Map Features
    road_edges = {}
    crosswalks = {}
    stop_signs = {}
    if 'roadEdge' in data['road_info']:
        for i in range(len(data['road_info']['roadEdge']['id'])):
            road_edges[int(data['road_info']['roadEdge']['id'][i])] = data['road_info']['roadEdge']['polyline'][i][:, :2]
    if 'crosswalk' in data['road_info']:
        for i in range(len(data['road_info']['crosswalk']['id'])):
            crosswalks[int(data['road_info']['crosswalk']['id'][i])] = data['road_info']['crosswalk']['polygon'][i][:, :2]
    if 'stopSign' in data['road_info']:
        for i in range(len(data['road_info']['stopSign']['id'])):
            stop_signs[int(data['road_info']['stopSign']['id'][i])] = data['road_info']['stopSign']['position'][i][:2]

    return {'lanes': lanes, 
            'pre_pairs': pre_pairs, 
            'suc_pairs': suc_pairs, 
            'left_pairs': left_pairs, 
            'right_pairs': right_pairs,
            'road_edges': road_edges,
            'crosswalks': crosswalks,
            'stop_signs': stop_signs}


# --- OBJECT (AGENT) EXTRACTION ---

def _parse_object_state(states, final_state):
    """
    Extracts time-series data for an object (position, heading, velocity).
    If a state is invalid (missing), it fills it with ERR_VAL.
    """
    return {
        "position": [{
            "x": state['centerX'],
            "y": state['centerY']
        } if state['valid'] else {
            "x": ERR_VAL,
            "y": ERR_VAL
        } for state in states],
        "width": final_state['width'],
        "length": final_state['length'],
        "heading": [
            math.degrees(state['heading']) if state['valid'] else ERR_VAL
            for state in states
        ],  
        "velocity": [{
            "x": state['velocityX'],
            "y": state['velocityY']
        } if state['valid'] else {
            "x": ERR_VAL,
            "y": ERR_VAL
        } for state in states],
        "valid": [state['valid'] for state in states]
    }


def _init_object(track):
    """
    Construct a dict representing the state of a single object (vehicle, cyclist, pedestrian).
    It parses the entire history of the object in this scenario.
    """
    final_valid_index = 0
    # Find the last valid state to get dimensions (width/length)
    for i, state in enumerate(track['states']):
        if state['valid']:
            final_valid_index = i

    # Skip if dimension info is missing
    if 'width' not in track['states'][final_valid_index]:
        return None

    obj = _parse_object_state(track['states'], track['states'][final_valid_index])
    obj["type"] = _WAYMO_OBJECT_STR[track['objectType']]
    return obj


def get_objects(scenario_list, index):
    """
    Iterates through all tracks in a scenario to get all agents.
    Also identifies which object is the 'Self-Driving Car' (AV).
    """
    objects = []
    av_objects_idx = -1
    
    scen = scenario_list[index]
    av_idx = scen['sdcTrackIndex'] # Index of the autonomous vehicle
    
    for i, track in enumerate(scen['tracks']):
        if i == av_idx:
            av_objects_idx = len(objects)
        
        obj_to_append = _init_object(track)
        if obj_to_append is not None:
            objects.append(obj_to_append)

    assert av_objects_idx != -1
    
    return objects, av_objects_idx


# --- DATA COLLECTION WORKER ---

def get_road_info(scenario_list, index):
    """
    Parses the map features (MapFeatures) from the protobuf scenario.
    """
    scen = scenario_list[index]
    map_feature = dict()

    road_keys = dict()
    road_keys['crosswalk'] = ['polygon']
    road_keys['stopSign'] = ['position']
    road_keys['roadEdge'] = ['polyline']

    if 'mapFeatures' not in scen:
        return None
    
    # Group features by type (lane, roadEdge, etc.)
    for mf in scen['mapFeatures']:
        key = list(mf.keys())[1]
        if key in map_feature.keys():
            map_feature[key] += [mf]
        else:
            map_feature[key] = [mf]
    
    road_info = dict()
    for key in map_feature.keys():
        if key == 'lane':
            road_info[key] = road_info_lane(map_feature[key]) 
        elif key in ['roadEdge', 'crosswalk', 'stopSign']:
            road_info[key] = road_info_except_lane(map_feature[key],road_keys)  
        
    return road_info


def collect_data(cfg, output_path, files_path, files, chunk):
    """
    The main worker loop.
    1. Reads a chunk of TFRecord files.
    2. Parses protobufs.
    3. Extracts Map and Objects.
    4. Saves the result as a .pkl file.
    """
    for c in tqdm(chunk):
        filename_path = os.path.join(files_path, files[c])
        # Use TensorFlow to read the dataset
        dataset = tf.data.TFRecordDataset(filename_path, compression_type='')
        scenario_list = []    
        
        # Convert TFRecord binary to Python Dicts
        for data in dataset:
            proto_string = data.numpy()
            proto = scenario_pb2.Scenario()
            proto.ParseFromString(proto_string)
            scenario_dict = MessageToDict(proto)
            scenario_list += [scenario_dict]
        
        # Process each scenario in the file
        for i in range(len(scenario_list)):
            output_file = f'{files[c]}_{i}.pkl'
        
            data = {}
            # 1. Get raw road info
            road_info = get_road_info(scenario_list, i)
            if road_info is None:
                continue
            data['road_info'] = road_info
            
            if 'lane' not in data['road_info']:
                continue
            
            # 2. Build the connectivity graph
            data['graph'] = get_lane_graph(data)
            
            scenario = {}
            # 3. Finalize lane graph structure
            lane_graph = process_lanegraph(data)
            # 4. Extract objects (cars, peds)
            objects, av_idx = get_objects(scenario_list, i)

            # (Visualization code omitted for brevity)

            scenario['lane_graph'] = lane_graph
            scenario['objects'] = objects
            scenario['av_idx'] = av_idx 

            # 5. Save to disk
            scenario_path = os.path.join(output_path, output_file)
            with open(scenario_path, "wb") as f:
                pickle.dump(scenario, f)


# --- MULTIPROCESSING HELPERS ---

def _work_one_chunk(idx, cfg_dict):
    """
    Helper function for the multiprocessing Pool.
    It reconstructs the Hydra config inside the child process and runs the logic.
    """
    # Re-create Hydra config in the subprocess
    cfg = OmegaConf.create(cfg_dict)
    cfg.generate_waymo_dataset.chunk_idx = idx
    _run_one_cfg(cfg)                 


def _run_one_cfg(cfg):
    """
    Determines which folder to read from (Train/Val/Test) and calculates 
    start/end indices for the chunk of files to process.
    """
    if cfg.generate_waymo_dataset.mode == 'train':
        files_path = cfg.waymo_train_folder
        output_path = cfg.generate_waymo_dataset.output_data_folder_train
    elif cfg.generate_waymo_dataset.mode == 'val':
        files_path = cfg.waymo_val_folder
        output_path = cfg.generate_waymo_dataset.output_data_folder_val
    else:
        files_path = cfg.waymo_test_folder
        output_path = cfg.generate_waymo_dataset.output_data_folder_test

    files = sorted(os.listdir(files_path))
    
    # Calculate the slice of files this worker should handle
    start = cfg.generate_waymo_dataset.chunk_idx * cfg.generate_waymo_dataset.chunk_size
    end   = start + cfg.generate_waymo_dataset.chunk_size
    chunk = [i for i in range(start, min(end, len(files)))]
    if not chunk:
        return

    os.makedirs(output_path, exist_ok=True)
    collect_data(cfg, output_path, files_path, files, chunk)


# --- MAIN ENTRY POINT ---

@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg):
    """
    Main function managed by Hydra.
    If chunk_idx >= 0: It runs a specific chunk (single process).
    If chunk_idx < 0: It detects available cores and launches a Pool of workers 
                      to process the whole dataset in parallel.
    """
    # Single chunk mode (e.g., for debugging or Slurm arrays)
    if cfg.generate_waymo_dataset.chunk_idx >= 0:
        _run_one_cfg(cfg)
        return

    # --- PARALLEL EXECUTION (FAN OUT) ---
    if cfg.generate_waymo_dataset.mode == 'train':
        total_chunks = 20
    else:               # val or test
        total_chunks = 5

    # Determine how many workers to spawn
    n_workers = min(cfg.generate_waymo_dataset.get("num_workers", mp.cpu_count()),
                    total_chunks)
    print("Num workers: ", n_workers)
    print("Total chunks: ", total_chunks)
    print("Chunk size: ", cfg.generate_waymo_dataset.chunk_size)
    
    # Convert config to a standard dict so it can be pickled and sent to workers
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    with mp.Pool(processes=n_workers) as pool:
        pool.starmap(_work_one_chunk,
                     [(i, cfg_dict) for i in range(total_chunks)])


if __name__ == "__main__":
    # 'spawn' is safer for multiprocessing with TensorFlow/CUDA contexts
    mp.set_start_method("spawn", force=True)
    main()