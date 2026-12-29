"""
Train temporal missingness model for the MELD dataset.
Usage:

python -m reintegration.train \
  --dataset iemocap \
  --data_dir /mnt/c/Users/aymie/Documents/UK_projects/masters-proj/my_extensions/reintegration/output \
  --modality multimodal \
  --audio_feat mfcc --text_feat mobilebert \
  --fed_alg fed_avg --availability_process markov \
  --num_epochs 200 --local_epochs 1 --sample_rate 1.0 --batch_size 16 \
  --hid_size 128 --learning_rate 0.01 --en_att --att_name fuse_base \
  --eval_only \
  --ckpt_path "/mnt/c/Users/aymie/Documents/UK_projects/masters-proj/my_extensions/reintegration/output/log/fed_avg/iemocap/mfcc_mobilebert/fuse_base/hid128_le1_lr001_bs16_sr10_ep100/fold2/model.pt"

python -m reintegration.train \
    --holdout_clients 8 9 \
    --mask_modality audio \
    --dataset iemocap \
    --data_dir reintegration/output \
    --modality multimodal \
    --audio_feat mfcc \
    --text_feat mobilebert \
    --fed_alg fed_avg \
    --num_epochs 60 \
    --local_epochs 1 \
    --sample_rate 1.0 \
    --batch_size 16 \
    --hid_size 128 \
    --learning_rate 0.01 \
    --en_att \
    --att_name fuse_base \
    --availability_process markov \

"""
import torch
import json
import random
import re
import numpy as np
import torch.nn as nn
import argparse, logging
import torch.multiprocessing
import copy, time, shutil, sys, os, pdb, gc
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


from tqdm import tqdm
from pathlib import Path


from reintegration.constants import constants
from reintegration.trainers.server_trainer import Server, sanitize_for_json
from reintegration.model.mm_models import SERClassifier, SceneGRUWrapper
from reintegration.dataloader.dataload_manager import DataloadManager

# from my_extensions.reintegration.trainers.fed_rs_trainer import ClientFedRS
from reintegration.trainers.fed_avg_trainer import ClientFedAvg
# from my_extensions.reintegration.trainers.scaffold_trainer import ClientScaffold

import sys
from pathlib import Path

# define logging console
import logging
logging.basicConfig(
    format='%(asctime)s %(levelname)-3s ==> %(message)s', 
    level=logging.INFO, 
    datefmt='%Y-%m-%d %H:%M:%S'
)


def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def fold_indices_for_run(args):
    """
    Training always uses folds 1..5. Eval-only runs a single fold when
    --eval_fold is set or --ckpt_path contains .../fold{N}/... (typical layout).
    """
    if not getattr(args, 'eval_only', False):
        return list(range(1, 6))
    if getattr(args, 'eval_fold', None) is not None:
        return [int(args.eval_fold)]
    ckpt = getattr(args, 'ckpt_path', None)
    if ckpt:
        m = re.search(r'fold(\d+)', str(ckpt), re.IGNORECASE)
        if m:
            return [int(m.group(1))]
    logging.warning(
        "Eval-only: could not infer fold from --ckpt_path; running all folds 1..5 "
        "(each loads the same checkpoint — prefer paths like .../fold3/model.pt)."
    )
    return list(range(1, 6))


def parse_args():
    # read path config files
    path_conf = dict()
    with open(str(Path(os.path.realpath(__file__)).parents[0].joinpath('system.cfg'))) as f:
        for line in f:
            key, val = line.strip().split('=')
            path_conf[key] = val.replace("\"", "")

    # If default setting
    if path_conf["data_dir"] == ".":
        path_conf["data_dir"] = str(Path(os.path.realpath(__file__)).parents[0].joinpath('MELD.Raw'))
    if path_conf["output_dir"] == ".":
        path_conf["output_dir"] = str(Path(os.path.realpath(__file__)).parents[0].joinpath('output'))

    parser = argparse.ArgumentParser(description='FedMultimoda experiments')
    parser.add_argument(
        '--data_dir', 
        default=path_conf["output_dir"],
        type=str, 
        help='output feature directory'
    )
    
    parser.add_argument(
        '--audio_feat', 
        default='mfcc',
        type=str,
        help="audio feature name",
    )
    
    parser.add_argument(
        '--text_feat', 
        default='mobilebert',
        type=str,
        help="text embedding feature name",
    )
    
    parser.add_argument(
        '--att', 
        type=bool, 
        default=False,
        help='self attention applied or not'
    )
    
    parser.add_argument(
        "--en_att",
        dest='att',
        action='store_true',
        help="enable self-attention"
    )

    parser.add_argument(
        '--att_name',
        type=str, 
        default='multihead',
        help='attention name'
    )

    parser.add_argument(
        '--audio_only',
        type=bool,
        default=False,
        help='use audio modality only (text branch zeroed before fusion)',
    )
    parser.add_argument(
        '--en_audio_only',
        dest='audio_only',
        action='store_true',
        help='enable audio-only mode (text branch zeroed before fusion)',
    )

    parser.add_argument(
        '--text_only',
        type=bool,
        default=False,
        help='use text modality only (audio branch zeroed before fusion)',
    )
    parser.add_argument(
        '--en_text_only',
        dest='text_only',
        action='store_true',
        help='enable text-only mode (audio branch zeroed before fusion)',
    )

    parser.add_argument(
        '--learning_rate', 
        default=0.01,
        type=float,
        help="learning rate",
    )

    parser.add_argument(
        '--global_learning_rate', 
        default=0.05,
        type=float,
        help="learning rate",
    )

    parser.add_argument(
        '--mu',
        type=float, 
        default=0.001,
        help='Fed prox term'
    )
    
    parser.add_argument(
        '--sample_rate', 
        default=0.1,
        type=float,
        help="client sample rate",
    )
    
    parser.add_argument(
        '--num_epochs', 
        default=300,
        type=int,
        help="total training rounds",
    )

    parser.add_argument(
        '--test_frequency', 
        default=1,
        type=int,
        help="perform test frequency",
    )
    
    parser.add_argument(
        '--local_epochs', 
        default=1,
        type=int,
        help="local epochs",
    )
    
    parser.add_argument(
        '--optimizer', 
        default='sgd',
        type=str,
        help="optimizer",
    )
    
    parser.add_argument(
        '--fed_alg', 
        default='fed_avg',
        type=str,
        help="federated learning aggregation algorithm",
    )
    
    parser.add_argument(
        '--batch_size',
        default=16,
        type=int,
        help="training batch size",
    )
    
    parser.add_argument(
        '--hid_size',
        type=int, 
        default=64,
        help='RNN hidden size dim'
    )

    
    parser.add_argument(
        "--missing_modality",
        type=bool, 
        default=False,
        help="missing modality simulation",
    )
    
    parser.add_argument(
        "--en_missing_modality",
        dest='missing_modality',
        action='store_true',
        help="enable missing modality simulation",
    )
    
    parser.add_argument(
        "--missing_modailty_rate",
        type=float, 
        default=0.5,
        help='missing rate for modality; 0.9 means 90%% missing'
    )
    
    parser.add_argument(
        "--missing_label",
        type=bool, 
        default=False,
        help="missing label simulation",
    )
    
    parser.add_argument(
        "--en_missing_label",
        dest='missing_label',
        action='store_true',
        help="enable missing label simulation",
    )
    
    parser.add_argument(
        "--missing_label_rate",
        type=float, 
        default=0.5,
        help='missing rate for modality; 0.9 means 90%% missing'
    )
    
    parser.add_argument(
        '--label_nosiy', 
        type=bool, 
        default=False,
        help='clean label or nosiy label'
    )
    
    parser.add_argument(
        "--en_label_nosiy",
        dest='label_nosiy',
        action='store_true',
        help="enable label noise simulation",
    )

    parser.add_argument(
        "--reint_reset_at_return",
        action="store_true",
        help=(
            "Run an additional reintegration-boundary ablation. "
            "Scene-GRU state evolves normally during absence, then is reset "
            "immediately before each 0->1 modality-return timestep."
        ),
    )

    parser.add_argument(
        '--label_nosiy_level', 
        type=float, 
        default=0.1,
        help='nosiy level for labels; 0.9 means 90% wrong'
    )
    
    parser.add_argument(
        '--modality', 
        type=str, 
        default='multimodal',
        help='modality type'
    )
    
    parser.add_argument(
        "--dataset", 
        type=str, 
        default="meld",
        help='data set name'
    )


    #------------------------------------------------------------------------------------------------
    ## ADDED FOR REINTEGRATION EXPERIMENTS
    parser.add_argument(
        "--availability_process",
        type=str,
        # default="bernoulli",
        default="markov",
        choices=("bernoulli", "markov"),
        help="Availability process: bernoulli (per-client whole-sequence) or markov (per-timestep from sidecar).",
    )
    parser.add_argument(
        "--availability_sidecar_path",
        type=str,
        default=None,
        help="Path to precomputed availability .pkl for markov; required when availability_process=markov.",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=None,
        help="Path to model.pt for reintegration eval (e.g. best epoch 44). Overrides result_path/model.pt when set.",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip training; load checkpoint and run reintegration eval only (use with --ckpt_path).",
    )
    parser.add_argument(
        "--eval_fold",
        type=int,
        default=None,
        choices=(1, 2, 3, 4, 5),
        help=(
            "Eval-only: run this fold only (default: parse fold N from --ckpt_path "
            "when it contains .../foldN/...)."
        ),
    )
    parser.add_argument(
        "--mask_modality",
        type=str,
        default="audio",
        choices=("audio", "text"),
        help="Which modality the Markov mask is applied to during reintegration eval (default: audio).",
    )
    parser.add_argument(
        "--holdout_clients",
        type=str,
        nargs="*",
        default=[],
        help=(
            "Client IDs to hold out from FL training (e.g. --holdout_clients 8 9). "
            "Held-out clients are excluded from every FL round but are evaluated on "
            "UAR and reintegration metrics after training completes."
        ),
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help=(
            "Optional extra directory segment under log/... and result/... so parallel "
            "jobs (e.g. different --mask_modality or holdout) do not overwrite checkpoints "
            "and result.json. Use a short filesystem-safe label, e.g. mask_text_ses5."
        ),
    )
    parser.add_argument(
        "--client_schedule_seed",
        type=int,
        default=None,
        help=(
            "If set, FedAvg partial-participation subsamples use "
            "seed + 100000*fold_idx + round (same fold/round index as before). "
            "Use the same value across runs to match client schedules across experiments; "
            "omit to keep the legacy schedule (100000*fold_idx + round only)."
        ),
    )
    parser.add_argument(
        "--reint_reset_scene_hidden",
        action="store_true",
        help=(
            "After standard reintegration eval, run again with scene GRU hidden reset "
            "every utterance (zero h0 each step) — utterance-level recovery ablation."
        ),
    )
    parser.add_argument(
        "--reint_collect_fuse_attention",
        action="store_true",
        help=(
            "During reintegration eval, collect FuseBase attention entropy on the masked pass "
            "at reintegration timesteps vs stable-present timesteps (requires fuse_base)."
        ),
    )
    parser.add_argument(
        "--reint_save_timestep_detail",
        action="store_true",
        help=(
            "Add recovery_timestep_detail (per window timestep) and fuse attention "
            "timestep_detail to reintegration JSON — fine-grained rows keyed by "
            "scene_batch_idx and t_abs."
        ),
    )
    parser.add_argument(
        "--reint_ghost_pass",
        action="store_true",
        help=(
            "During reintegration eval, run a third ghost forward pass (null absent "
            "modality after its RNN, before fusion) and record stable-vs-ghost and "
            "masked-vs-ghost hidden cosine metrics over absence periods."
        ),
    )

    parser.add_argument(
        "--reint_matched_reset_missingness",
        action="store_true",
        help=(
            "Run stable and masked trajectories with identical scene-GRU resets "
            "at timesteps where the masked modality is absent."
        ),
    )

    parser.add_argument(
        "--reint_collect_modality_contribution",
        action="store_true",
        help=(
            "During reintegration eval, measure instantaneous counterfactual "
            "modality contribution at every timestep. The full-modality and "
            "modality-removed utterance are evaluated from the same stable "
            "scene-GRU history so the measurement is not contaminated by "
            "accumulated missingness."
        ),
    )
    #------------------------------------------------------------------------------------------------
    args = parser.parse_args()
    return args

if __name__ == '__main__':

    # argument parser
    args = parse_args()
    if getattr(args, "client_schedule_seed", None) is not None:
        logging.info(
            "Client schedule seed is set (%s): per-round FL subsamples match other runs using the same seed.",
            args.client_schedule_seed,
        )
    fold_list = fold_indices_for_run(args)
    if args.eval_only:
        logging.info("Eval-only: will run fold(s) %s", fold_list)

    # data manager
    dm = DataloadManager(args)
    dm.get_text_feat_path()
    # find device
    device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available(): print('GPU available, use GPU')
    save_result_dict = dict()

    if args.fed_alg in ['fed_avg', 'fed_prox', 'fed_opt']:
        Client = ClientFedAvg
    # elif args.fed_alg in ['scaffold']:
    #     Client = ClientScaffold
    # elif args.fed_alg in ['fed_rs']:
        # Client = ClientFedRS

    # load simulation feature
    # Load partition so we have scene structure for label dist and dataloaders
    partition_path = Path(args.data_dir).joinpath('partition', args.dataset, 'partition.json')
    with open(str(partition_path)) as f:
        partition = json.load(f)

    # load client ids
    dm.get_client_ids()
    # set dataloaders
    dataloader_dict = dict()
    logging.info('Reading Data')

    for client_id in tqdm(dm.client_ids):
        audio_feat_dict = dm.load_audio_feat(client_id=client_id)
        text_feat_dict  = dm.load_text_feat(client_id=client_id)

        # scenes for this client/split from partition (nested: scenes → utterances)
        scenes = partition[str(client_id)]

        dm.get_label_dist(scenes, client_id)

        shuffle    = client_id not in ['dev', 'test']
        # apply_mask=True for all splits so that dev/test dataloaders carry Markov
        # masks. Training ignores scene_mask (stable-only). Dev/test need
        # the masks so run_reintegration_eval() can locate reintegration events
        # (mask[t-1]==0, mask[t]==1) and run the stable vs masked contrast.
        # server.inference() uses the stable condition for UAR tracking throughout.
        apply_mask = True

        dataloader_dict[client_id] = dm.set_scene_dataloader(
            scenes          = scenes,
            audio_feat_dict = audio_feat_dict,
            text_feat_dict  = text_feat_dict,
            default_feat_shape_a = np.array([1000, constants.feature_len_dict["mfcc"]]),
            default_feat_shape_b = np.array([10,   constants.feature_len_dict["mobilebert"]]),
            p_stay_absent   = 0.7,
            p_stay_present  = 0.75,
            shuffle         = shuffle,
            apply_mask      = apply_mask,
        )
        # All-zeros audio ablation: same test scenes with p_stay_absent=1.0 so audio
        # never transitions to present. run_reintegration_eval gives preds_stable vs
        # preds_masked (all-zeros) and delta_uar = uar_stable - uar_masked.
        if client_id == 'test':
            dataloader_dict['test_all_zeros_audio'] = dm.set_scene_dataloader(
                scenes          = scenes,
                audio_feat_dict = audio_feat_dict,
                text_feat_dict  = text_feat_dict,
                default_feat_shape_a = np.array([1000, constants.feature_len_dict["mfcc"]]),
                default_feat_shape_b = np.array([10,   constants.feature_len_dict["mobilebert"]]),
                p_stay_absent   = 1.0,
                p_stay_present  = 0.75,
                shuffle         = False,
                apply_mask      = apply_mask,
            )
        
    for fold_idx in fold_list:
        # number of clients
        client_ids = [client_id for client_id in dm.client_ids if client_id not in ['dev', 'test']]
        num_of_clients = len(client_ids)
        # set seeds
        set_seed(8*fold_idx)
        # loss function
        criterion = nn.NLLLoss().to(device)
        # Define the model
        # SERClassifier: utterance-level encoder (intra-utterance features)
        # SceneGRUWrapper: cross-utterance GRU wrapper
        # The scene GRU hidden state carries absence history across utterances,
        # which is the mechanism through which reintegration effects manifest.
        utterance_encoder = SERClassifier(
            num_classes=constants.num_class_dict[args.dataset],
            audio_input_dim=constants.feature_len_dict[args.audio_feat],
            text_input_dim=constants.feature_len_dict[args.text_feat],
            d_hid=args.hid_size,
            en_att=args.att,
            att_name=args.att_name,
            audio_only=args.audio_only,
            text_only=args.text_only,
        )
        global_model = SceneGRUWrapper(
            utterance_encoder=utterance_encoder,
            num_classes=constants.num_class_dict[args.dataset],
            d_hid=args.hid_size,
            mask_modality=args.mask_modality,
        )
        global_model = global_model.to(device)

        # initialize server
        server = Server(
            args, 
            global_model, 
            device=device, 
            criterion=criterion,
            client_ids=client_ids
        )

        server.initialize_log(fold_idx)
        server.sample_clients(
            num_of_clients,
            sample_rate=args.sample_rate,
            fold_idx=fold_idx,
        )

        # save json path
        _result_parts = [
            'result',
            args.fed_alg,
            args.dataset,
            server.feature,
            server.att,
            server.model_setting_str,
        ]
        if getattr(args, 'run_name', None) and str(args.run_name).strip():
            _result_parts.append(str(args.run_name).strip())
        save_json_path = Path(os.path.realpath(__file__)).parents[2].joinpath(*_result_parts)
        Path.mkdir(
            save_json_path, 
            parents=True, 
            exist_ok=True
        )

        server.save_json_file(
            dm.label_dist_dict, 
            save_json_path.joinpath('label.json')
        )
        
        # set seeds again
        set_seed(8*fold_idx)

        if args.eval_only:
            if not getattr(args, 'ckpt_path', None):
                raise ValueError("--eval_only requires --ckpt_path (path to model.pt).")
            server.result_path = Path(args.ckpt_path).parent
            save_result_dict[f'fold{fold_idx}'] = {}

        holdout_set = set(str(c) for c in args.holdout_clients)
        if holdout_set:
            logging.info("Holdout clients (excluded from FL training): %s", sorted(holdout_set))

        # Training steps (skipped when --eval_only)
        for epoch in range(0 if args.eval_only else int(args.num_epochs)):
            # define list varibles that saves the weights, loss, num_sample, etc.
            server.initialize_epoch_updates(epoch)
            # 1. Local training, return weights in fed_avg, return gradients in fed_sgd
            skip_client_ids = list()
            for idx in server.clients_list[epoch]:
                # Local training
                client_id = client_ids[idx]
                # Skip held-out clients — they are never used for training
                if client_id in holdout_set:
                    continue
                dataloader = dataloader_dict[client_id]
                if dataloader is None:
                    skip_client_ids.append(client_id)
                    continue
                
                # initialize client object
                client = Client(
                    args, 
                    device, 
                    criterion, 
                    dataloader, 
                    model=copy.deepcopy(server.global_model),
                    label_dict=dm.label_dist_dict[client_id],
                    num_class=constants.num_class_dict[args.dataset]
                )

                if args.fed_alg == 'scaffold':
                    client.set_control(
                        server_control=copy.deepcopy(server.server_control), 
                        client_control=copy.deepcopy(server.client_controls[client_id])
                    )
                    client.update_weights()

                    # server append updates
                    server.set_client_control(client_id, copy.deepcopy(client.client_control))
                    server.save_train_updates(
                        copy.deepcopy(client.get_parameters()), 
                        client.result['sample'], 
                        client.result,
                        delta_control=copy.deepcopy(client.delta_control)
                    )
                else:
                    client.update_weights()
                    # server append updates
                    server.save_train_updates(
                        copy.deepcopy(client.get_parameters()), 
                        client.result['sample'], 
                        client.result
                    )
                del client
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # logging skip client
            logging.info(f'Client Round: {epoch}, Skip client {skip_client_ids}')

            # 2. aggregate, load new global weights
            if len(server.num_samples_list) == 0: continue
            server.average_weights()
            logging.info('---------------------------------------------------------')
            server.log_classification_result(
                data_split='train', 
                metric='uar'
            )
            if epoch % args.test_frequency == 0:
                with torch.no_grad():
                    # 3. Perform the validation on dev set
                    server.inference(dataloader_dict['dev'])
                    server.result_dict[epoch]['dev'] = server.result
                    server.log_classification_result(
                        data_split='dev', 
                        metric='uar'
                    )

                    # 4. Perform the test on holdout set
                    server.inference(dataloader_dict['test'])
                    server.result_dict[epoch]['test'] = server.result
                    server.log_classification_result(
                        data_split='test', 
                        metric='uar'
                    )
                
                logging.info('---------------------------------------------------------')
                server.log_epoch_result(
                    metric='uar'
                )
            logging.info('---------------------------------------------------------')

        # Performance save code (skip when eval_only; already set to {} above)
        if not args.eval_only:
            save_result_dict[f'fold{fold_idx}'] = server.summarize_dict_results()

        # Free the per-epoch result accumulator before reintegration eval.
        server.result_dict.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        server.result_dict.clear()

        #------------------------------------------------------------------------------------------------
        ## REINTEGRATION EVAL 
        # Runs once after FL training completes, on the best checkpoint
        # (selected by dev UAR). The model was trained stable-only and has
        # never seen audio absence. Any positive mean_delta at offset 0
        # is the unmitigated reintegration cost.
        
        _reint_ok = (
            getattr(args, 'availability_process', None) == 'markov'
            and dataloader_dict is not None
            and dataloader_dict.get('dev') is not None
            and dataloader_dict.get('test') is not None
        )
        logging.info(
            "Reintegration: availability_process=%s has_dev=%s has_test=%s => run=%s",
            getattr(args, 'availability_process', None),
            dataloader_dict.get('dev') is not None if dataloader_dict else False,
            dataloader_dict.get('test') is not None if dataloader_dict else False,
            _reint_ok,
        )
        reint_splits = None
        holdout_reint_detail = {}
        if _reint_ok:
            try:
                # Load best checkpoint before running reintegration eval
                best_ckpt_path = Path(args.ckpt_path) if getattr(args, 'ckpt_path', None) else server.result_path.joinpath('model.pt')
                if best_ckpt_path.exists():
                    server.global_model.load_state_dict(
                        torch.load(str(best_ckpt_path), map_location=device)
                    )
                    logging.info("Reintegration eval: loaded best checkpoint from %s", best_ckpt_path)
                else:
                    logging.warning("Reintegration eval: no checkpoint found, using final model weights")

                with torch.no_grad():
                    reint_dev = server.run_reintegration_eval(
                        dataloader_dict['dev'], split_label='dev', recovery_window=4
                    )
                    reint_test = server.run_reintegration_eval(
                        # dataloader_dict['test'], split_label='test'
                        dataloader_dict['test'], split_label='test', recovery_window=4
                    )
                    # reint_test_all_zeros = server.run_reintegration_eval(
                    #     dataloader_dict['test_all_zeros_audio'],
                    #     split_label='test_all_zeros_audio',
                    # )
                logging.info(
                    "Reintegration eval order (see [dev] / [test] / [test_all_zeros_audio] "
                    "prefixes on the detailed lines above): dev → test → test_all_zeros_audio."
                )
                save_result_dict[f'fold{fold_idx}']['reintegration_dev']  = reint_dev
                save_result_dict[f'fold{fold_idx}']['reintegration_test'] = reint_test
                # save_result_dict[f'fold{fold_idx}']['reintegration_test_all_zeros_audio'] = reint_test_all_zeros
                reint_splits = {
                    'dev': reint_dev,
                    'test': reint_test,
                    # 'test_all_zeros_audio': reint_test_all_zeros,
                }

                
                # Ablation 1
                # matched_reset_during_missingness=True
                # matched_reset_at_reintegration=False

                # Ablation 2
                # matched_reset_during_missingness=True
                # matched_reset_at_reintegration=True

                # Ablation 3
                # matched_reset_during_missingness=False
                # matched_reset_at_reintegration=True

                if getattr(args, "reint_matched_reset_missingness", False):
                    with torch.no_grad():
                        reint_test_matched_reset = server.run_reintegration_eval(
                            dataloader_dict["test"],
                            split_label="test_matched_reset_missingness",
                            recovery_window=4,
                            reset_scene_hidden_each_step=False,
                            matched_reset_during_missingness=False,
                            matched_reset_at_reintegration=True,
                        )

                    save_result_dict[f"fold{fold_idx}"][
                        "reintegration_test_matched_reset_missingness"
                    ] = reint_test_matched_reset

                    reint_splits[
                        "test_matched_reset_missingness"
                    ] = reint_test_matched_reset

                if getattr(args, "reint_reset_at_return", False):
                    with torch.no_grad():
                        reint_test_return_reset = server.run_reintegration_eval(
                            dataloader_dict["test"],
                            split_label="test",
                            recovery_window=4,
                            reset_scene_hidden_each_step=False,
                            reset_scene_hidden_at_reintegration=True,
                        )

                    save_result_dict[f"fold{fold_idx}"][
                        "reintegration_test_reset_at_return"
                    ] = reint_test_return_reset

                    reint_splits[
                        "test_reset_at_return"
                    ] = reint_test_return_reset
                    

                if getattr(args, 'reint_reset_scene_hidden', False):
                    with torch.no_grad():
                        reint_dev_reset = server.run_reintegration_eval(
                            dataloader_dict['dev'],
                            split_label='dev',
                            reset_scene_hidden_each_step=True,
                        )
                        reint_test_reset = server.run_reintegration_eval(
                            dataloader_dict['test'],
                            split_label='test',
                            recovery_window=4,
                            reset_scene_hidden_each_step=True,
                        )
                        # reint_test_all_zeros_reset = server.run_reintegration_eval(
                        #     dataloader_dict['test_all_zeros_audio'],
                        #     split_label='test_all_zeros_audio',
                        #     reset_scene_hidden_each_step=True,
                        # )
                    save_result_dict[f'fold{fold_idx}'][
                        'reintegration_dev_reset_scene_hidden'
                    ] = reint_dev_reset
                    save_result_dict[f'fold{fold_idx}'][
                        'reintegration_test_reset_scene_hidden'
                    ] = reint_test_reset
                    # save_result_dict[f'fold{fold_idx}'][
                    #     'reintegration_test_all_zeros_audio_reset_scene_hidden'
                    # ] = reint_test_all_zeros_reset
                    reint_splits['dev_reset_scene_hidden'] = reint_dev_reset
                    reint_splits['test_reset_scene_hidden'] = reint_test_reset
                    # reint_splits['test_all_zeros_audio_reset_scene_hidden'] = (
                    #     reint_test_all_zeros_reset
                    # )
            except Exception as e:
                logging.exception("Reintegration eval failed: %s", e)
                print("Reintegration eval FAILED:", e)
        else:
            logging.info("Reintegration: skipped (need markov + dev + test loaders).")
            print("Reintegration: skipped (need markov + dev + test loaders).")
        #------------------------------------------------------------------------------------------------
        ## HOLDOUT CLIENT EVAL
        # Run inference + reintegration eval on clients that were withheld from FL training.
        # The best checkpoint (already loaded above) is used throughout.
        if holdout_set:
            save_result_dict[f'fold{fold_idx}']['holdout'] = {}
            for hcid in sorted(holdout_set):
                if hcid not in dataloader_dict:
                    logging.warning("Holdout client %s has no dataloader, skipping.", hcid)
                    continue
                try:
                    with torch.no_grad():
                        server.inference(dataloader_dict[hcid])
                    ho_uar = server.result.get('uar', float('nan'))
                    ho_acc = server.result.get('acc', float('nan'))
                    logging.info(
                        "Holdout client %s — UAR: %.2f%%, Acc: %.2f%%", hcid, ho_uar, ho_acc
                    )
                    ho_result = {'uar': ho_uar, 'acc': ho_acc}

                    if _reint_ok:
                        try:
                            with torch.no_grad():
                                reint_ho = server.run_reintegration_eval(
                                    dataloader_dict[hcid],
                                    split_label=f'holdout_{hcid}',
                                )
                            ho_result['reintegration'] = reint_ho
                            if getattr(args, 'reint_reset_scene_hidden', False):
                                with torch.no_grad():
                                    reint_ho_reset = server.run_reintegration_eval(
                                        dataloader_dict[hcid],
                                        split_label=f'holdout_{hcid}',
                                        reset_scene_hidden_each_step=True,
                                    )
                                ho_result['reintegration_reset_scene_hidden'] = (
                                    reint_ho_reset
                                )
                        except Exception as e:
                            logging.exception("Holdout reintegration eval failed for client %s: %s", hcid, e)
                        if _reint_ok and 'reintegration' in ho_result:
                            holdout_reint_detail[str(hcid)] = ho_result['reintegration']

                    save_result_dict[f'fold{fold_idx}']['holdout'][hcid] = ho_result
                except Exception as e:
                    logging.exception("Holdout inference failed for client %s: %s", hcid, e)
        if reint_splits is not None:
            _detail_path = save_json_path.joinpath(f'reintegration_detailed_fold{fold_idx}.json')
            _detail_payload = {
                'meta': {
                    'fold_idx': fold_idx,
                    'client_schedule_seed': getattr(args, 'client_schedule_seed', None),
                    'mask_modality': getattr(args, 'mask_modality', None),
                    'dataset': args.dataset,
                    'availability_process': getattr(args, 'availability_process', None),
                },
                'splits': reint_splits,
                'holdout': holdout_reint_detail,
            }
            server.save_json_file(
                sanitize_for_json(_detail_payload),
                _detail_path,
            )
            logging.info('Wrote per-event reintegration lists (delta_by_offset) to %s', _detail_path)
        #------------------------------------------------------------------------------------------------
        # output to results
        server.save_json_file(
            save_result_dict, 
            save_json_path.joinpath('result.json')
        )

    # Calculate the average of the 5-fold experiments
    save_result_dict['average'] = dict()
    for metric in ['uar', 'acc', 'top5_acc']:
        result_list = list()
        for key in save_result_dict:
            if metric not in save_result_dict[key]: continue
            result_list.append(save_result_dict[key][metric])
        save_result_dict['average'][metric] = np.nanmean(result_list)
    
    # dump the dictionary
    server.save_json_file(
        save_result_dict, 
        save_json_path.joinpath('result.json')
    )
