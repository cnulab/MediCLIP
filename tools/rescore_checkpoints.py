"""
[added, not in original code]
Score the saved checkpoints of a finished run with C2 / C3 scoring variants, WITHOUT training.

Used when a test-time scoring variant is added after a run has finished. Runs with
`save_eval_outputs: true` keep the checkpoints of the last 3 validations (epochs 40/45/50), which
are exactly the ones the tracker averages, and the 16 support-set filenames (for the C2 memory bank).

    python tools/rescore_checkpoints.py --run results/<timestamp> --variants C2C3        # in the `mediclip` conda env

Writes results/<run>/rescore.log (same line format as the training log); tools/collect_results.py
turns each variant into a tracker row. As a check, the original scoring is recomputed too and must
match the training log.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import torch
import yaml
from easydict import EasyDict
from torch.utils.data import DataLoader

import open_clip
import train as T
from datasets.dataset import ChexpertTestDataset, BrainMRITestDataset, BusiTestDataset
from models.Necker import Necker
from models.Adapter import Adapter
from models.MapMaker import MapMaker
from models.CoOp import PromptMaker
from utils.misc_helper import create_logger

TEST_SETS = {'chexpert': ChexpertTestDataset, 'brainmri': BrainMRITestDataset, 'busi': BusiTestDataset}


def main(opts):
    run = opts.run.rstrip('/\\')
    log_text = open(os.path.join(run, 'logger.log'), encoding='utf-8', errors='replace').read(20000)
    config_path = re.search(r"config_path='([^']+)'", log_text).group(1)
    with open(config_path) as f:
        config = EasyDict(yaml.load(f, Loader=yaml.FullLoader))
    args = EasyDict(config=config)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, preprocess, model_cfg = open_clip.create_model_and_transforms(config.model_name, config.image_size, device=device)
    for p in model.parameters():
        p.requires_grad_(False)
    config.model_cfg = model_cfg
    T.make_vision_takens_info(model, model_cfg, config.layers_out)

    necker = Necker(clip_model=model).to(model.device)
    adapter = Adapter(clip_model=model, target=model_cfg['embed_dim']).to(model.device)
    prompt_maker = PromptMaker(prompts=config.prompts, clip_model=model, n_ctx=config.n_learnable_token,
                               CSC=config.CSC, class_token_position=config.class_token_positions).to(model.device)
    map_maker = MapMaker(image_size=config.image_size).to(model.device)

    # the run's own support set (same 16 normal images as during training)
    with open(os.path.join(run, 'eval', 'support_set.json')) as f:
        support = EasyDict(data_to_iterate=[{'filename': n} for n in json.load(f)])
    memory_bank = T.build_memory_bank(args, model, necker, preprocess, support)

    config.score_ablation = opts.variants
    variants = T.selected_variants(config)
    scoring = dict(map='text', topk=None, weight=float(config.get('memory_weight', 0.5)), variants=variants)

    loaders = {}
    for name in config.test_datasets:
        ds = TEST_SETS[name](args=config, source=os.path.join(config.data_root, name), preprocess=preprocess)
        loaders[name] = DataLoader(ds, batch_size=config.batch_size, num_workers=2)

    logger = create_logger("logger", os.path.join(run, 'rescore.log'))
    logger.info("re-scoring saved checkpoints of {} (config {})".format(run, config_path))
    for name, _, _, typ, change, desc in variants:
        logger.info("score variant {} | type: {} | change: {} | description: {}".format(name, typ, change, desc))

    n_epochs = config.epoch
    last3 = [n_epochs - i * config.val_freq_epoch for i in (2, 1, 0)]
    for epoch in last3:
        path = os.path.join(run, 'checkpoints_{}.pkl'.format(epoch))
        if not os.path.exists(path):
            raise FileNotFoundError("{} missing (needs a run with save_eval_outputs: true)".format(path))
        ck = torch.load(path, map_location=model.device)
        adapter.load_state_dict(ck['adapter_state_dict'])
        prompt_maker.prompt_learner.load_state_dict(ck['prompt_state_dict'])
        results = T.validate(args, loaders, epoch - 1, model, necker, adapter, prompt_maker, map_maker,
                             memory_bank=memory_bank, scoring=scoring)
        for name, r in results.items():   # check: must equal the training log
            logger.info("({}) rescore check (original scoring), Epoch: {}, image auroc: {:.4f}".format(name, epoch, r['image-auroc']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, help='results/<timestamp> of a finished run')
    parser.add_argument('--variants', nargs='+', default=['C2C3'], help='SCORE_VARIANTS names (train.py)')
    opts = parser.parse_args()
    torch.multiprocessing.set_start_method("spawn")
    main(opts)
