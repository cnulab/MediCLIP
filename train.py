import open_clip
import torch
import yaml
from easydict import EasyDict
from models.Necker import Necker
from models.Adapter import Adapter
import math
import argparse
import warnings
from utils.misc_helper import *
from torch.utils.data import DataLoader
from models.MapMaker import MapMaker
from utils.losses import FocalLoss,BinaryDiceLoss
from datasets.dataset import TrainDataset,\
                                ChexpertTestDataset,\
                                BusiTestDataset,\
                                BrainMRITestDataset
import pprint
import json  # [added] save_eval_outputs
import torch.nn.functional as F  # [added] save_eval_outputs
import logging  # [added] C2/C3 scoring variants
import PIL.Image  # [added] C2 memory bank
from tqdm import tqdm
warnings.filterwarnings('ignore')


@torch.no_grad()
def make_vision_takens_info(model,model_cfg,layers_out):

    img = torch.ones((1,3,model_cfg['vision_cfg']['image_size'],
                          model_cfg['vision_cfg']['image_size'])).to(model.device)

    img_feature,tokens = model.encode_image(img,layers_out)

    if len(tokens[0].shape)==3:
        model.token_size= [int(math.sqrt(token.shape[1]-1)) for token in tokens]
        model.token_c= [token.shape[-1]  for token in tokens]
    else:
        model.token_size = [token.shape[2] for token in tokens]
        model.token_c = [token.shape[1] for token in tokens]

    model.embed_dim = model_cfg['embed_dim']
    print("model token size is {}".format(model.token_size)," model token dim is {}".format(model.token_c))


# ---------------------------------------------------------------------------------------------
# [added, not in original code] test-time scoring changes C2 and C3. Training is not affected.
#   C2 memory bank: config `memory_bank: fused | only` (+ `memory_weight`, default 0.5)
#   C3 image score: config `image_score: topk` (+ `topk_ratio`, default 0.01)
#   Absent = original scoring (text-prompt map, image score = highest pixel).
#   `score_ablation: true` additionally scores the SAME trained model with every variant below at
#   each validation (`score_ablation: [C2C3, ...]`: only the listed variants) and logs each as a
#   separate line (the tracker turns them into separate rows).
# ---------------------------------------------------------------------------------------------
# name, anomaly map, top-k ratio (None = highest pixel), tracker type, change id, description
SCORE_VARIANTS = [
    ('C2_memory_only', 'memory', None, 'variation', 'C2', 'Memory-bank map only, no text prompts (ablation; test-time only, no training)'),
    ('C2_fused', 'fused', None, 'major', 'C2', 'Memory-bank scoring fused 50/50 with the text map (test-time only, no training)'),
    # 'fused:<w>' = fused with memory weight w instead of `memory_weight` (C2 weight sweep)
    ('C2_fused_w0.25', 'fused:0.25', None, 'variation', 'C2', 'Memory-bank map fused with weight 0.25 (text 0.75) (test-time only, no training)'),
    ('C2_fused_w0.75', 'fused:0.75', None, 'variation', 'C2', 'Memory-bank map fused with weight 0.75 (text 0.25) (test-time only, no training)'),
    ('C3_top0.1pct', 'text', 0.001, 'variation', 'C3', 'Image score = mean of the top 0.1% pixels (test-time only, no training)'),
    ('C3_top1pct', 'text', 0.01, 'major', 'C3', 'Image score = mean of the top 1% pixels, original: highest pixel (test-time only, no training)'),
    ('C3_top5pct', 'text', 0.05, 'variation', 'C3', 'Image score = mean of the top 5% pixels (test-time only, no training)'),
    ('C2C3', 'fused', 0.01, 'major', 'C2+C3', 'C2 fused map + C3 top-1% image score (test-time only, no training)'),
]


def selected_variants(config):
    """`score_ablation: true` = all SCORE_VARIANTS; a list = only those names; absent = none."""
    sa = config.get('score_ablation', False)
    if sa is True:
        return list(SCORE_VARIANTS)
    if isinstance(sa, (list, tuple)):
        unknown = set(sa) - {v[0] for v in SCORE_VARIANTS}
        if unknown:
            raise NotImplementedError("unknown score variants: {}".format(sorted(unknown)))
        return [v for v in SCORE_VARIANTS if v[0] in sa]
    return []


@torch.no_grad()
def build_memory_bank(args, clip_model, necker, preprocess, train_dataset):
    """C2: frozen CLIP patch features (layers_out, CLS dropped) of the k normal support images.
    Images are read exactly like the test images. No DataLoader, so no random numbers are drawn
    and training stays identical to a run without the memory bank."""
    source = os.path.join(args.config.data_root, args.config.train_dataset)
    size = args.config.image_size
    images = [preprocess(PIL.Image.open(os.path.join(source, 'images', d['filename'])).convert('RGB')
                         .resize((size, size), PIL.Image.Resampling.BILINEAR))
              for d in train_dataset.data_to_iterate]
    per_layer = None
    for i in range(0, len(images), 8):
        x = torch.stack(images[i:i + 8]).to(clip_model.device)
        _, tokens = clip_model.encode_image(x, out_layers=args.config.layers_out)
        feats = [f.permute(0, 2, 3, 1).flatten(0, 2) for f in necker(tokens)]   # (B*h*w, C) per layer
        per_layer = feats if per_layer is None else [torch.cat([a, b]) for a, b in zip(per_layer, feats)]
    return [F.normalize(f, dim=-1) for f in per_layer]


@torch.no_grad()
def memory_anomaly_map(image_features, memory_bank, image_size):
    """C2: patch score = 0.5 * (1 - cosine similarity to the closest normal patch), averaged over
    layers and upsampled like MapMaker. Returns (B, image_size, image_size)."""
    maps = []
    for feat, bank in zip(image_features, memory_bank):
        B, C, h, w = feat.shape
        f = F.normalize(feat.permute(0, 2, 3, 1).reshape(B, h * w, C), dim=-1)
        sim = (f @ bank.T).max(dim=-1).values
        maps.append((0.5 * (1 - sim)).view(B, 1, h, w))
    m = torch.stack(maps).mean(dim=0)
    return F.interpolate(m, (image_size, image_size), mode='bilinear', align_corners=True)[:, 0]


def image_score_from_map(anomaly_map, topk_ratio=None):
    """Original: highest pixel. C3: mean of the top `topk_ratio` fraction of pixels."""
    flat = anomaly_map.flatten(1)
    if topk_ratio is None:
        return flat.max(dim=-1).values
    k = max(1, int(round(topk_ratio * flat.shape[1])))
    return flat.topk(k, dim=-1).values.mean(dim=-1)


def scoring_setup(config):
    """Main scoring of a run from the C2 / C3 config switches."""
    mem = config.get('memory_bank', None)
    if mem not in (None, 'fused', 'only'):
        raise NotImplementedError("memory_bank must be 'fused', 'only' or absent")
    img = config.get('image_score', None)
    if img not in (None, 'max', 'topk'):
        raise NotImplementedError("image_score must be 'max', 'topk' or absent")
    return dict(map={None: 'text', 'fused': 'fused', 'only': 'memory'}[mem],
                topk=float(config.get('topk_ratio', 0.01)) if img == 'topk' else None,
                weight=float(config.get('memory_weight', 0.5)))


def main(args):

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with open(args.config_path) as f:
        args.config = EasyDict(yaml.load(f, Loader=yaml.FullLoader))

    # [added, not in original code] opt-in seeding; without --seed behaviour is unchanged
    if args.seed is not None:
        set_seed(seed=args.seed)
        print("seed fixed to {}".format(args.seed))

    # [added, not in original code] quick code check: override the number of epochs.
    # Runs started with --epochs are ignored by tools/collect_results.py (not real experiments).
    if args.epochs is not None:
        args.config.epoch = args.epochs

    model, preprocess, model_cfg = open_clip.create_model_and_transforms(args.config.model_name, args.config.image_size, device=device)

    for param in model.parameters():
        param.requires_grad_(False)

    args.config.model_cfg = model_cfg

    make_vision_takens_info(model,
                            args.config.model_cfg,
                            args.config.layers_out)

    current_time = get_current_time()
    args.config.save_root=os.path.join(args.config.save_root,current_time)

    if not os.path.exists(args.config.save_root):
        os.makedirs(args.config.save_root)

    logger = create_logger("logger",os.path.join(args.config.save_root,'logger.log'))
    logger.info("config: {}".format(pprint.pformat(args)))

    necker = Necker(clip_model=model).to(model.device)
    adapter = Adapter(clip_model=model,target=args.config.model_cfg['embed_dim']).to(model.device)

    if args.config.prompt_maker=='coop':
        from models.CoOp import PromptMaker
        logger.info("load CoOp")
    else:
        raise NotImplementedError("type of prompt must in ['coop']")

    prompt_maker = PromptMaker(
        prompts=args.config.prompts,
        clip_model=model,
        n_ctx= args.config.n_learnable_token,
        CSC = args.config.CSC,
        class_token_position=args.config.class_token_positions,
    ).to(model.device)

    map_maker = MapMaker(image_size=args.config.image_size).to(model.device)

    optimizer = torch.optim.Adam([
            {'params': prompt_maker.prompt_learner.parameters(),'lr': 0.001},
            {'params': adapter.parameters(),"lr":0.001},
        ], lr=0.001, betas=(0.5, 0.999))

    # [added, not in original code] optional config key `lr_schedule: cosine` (C6): decay the learning
    # rate from 0.001 towards 0 over the run (stepped once per epoch). Absent = original fixed 0.001.
    scheduler = None
    if args.config.get('lr_schedule', None) == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.config.epoch)
    elif args.config.get('lr_schedule', None) is not None:
        raise NotImplementedError("lr_schedule must be 'cosine' or absent")

    train_dataset = TrainDataset(args=args.config,
                                    source=os.path.join(args.config.data_root,args.config.train_dataset),
                                    preprocess=preprocess,
                                    k_shot=args.k_shot)

    train_dataloader = DataLoader(train_dataset, batch_size=args.config.batch_size, shuffle=True, num_workers=2)

    # [added, not in original code] optional config key `save_eval_outputs: true`: keep raw evaluation
    # data for later analysis (see validate() and the checkpoint saving below). Absent = original behaviour.
    save_eval = bool(args.config.get('save_eval_outputs', False))
    eval_dir = os.path.join(args.config.save_root, 'eval') if save_eval else None
    if save_eval:
        os.makedirs(eval_dir, exist_ok=True)
        with open(os.path.join(eval_dir, 'support_set.json'), 'w') as f:
            json.dump([d['filename'] for d in train_dataset.data_to_iterate], f, indent=1)

    # [added, not in original code] C2 / C3 test-time scoring (see SCORE_VARIANTS above)
    scoring = scoring_setup(args.config)
    scoring['variants'] = selected_variants(args.config)
    memory_bank = None
    if scoring['map'] != 'text' or scoring['variants']:
        memory_bank = build_memory_bank(args, model, necker, preprocess, train_dataset)
        logger.info("memory bank: {} patches x {} layers".format(memory_bank[0].shape[0], len(memory_bank)))
    logger.info("scoring: map={}, top-k ratio={}, memory weight={}".format(
        scoring['map'], scoring['topk'], scoring['weight']))
    for name, _, _, typ, change, desc in scoring['variants']:
        logger.info("score variant {} | type: {} | change: {} | description: {}".format(name, typ, change, desc))

    test_dataloaders = {}
    best_record = {}

    for test_dataset_name in args.config.test_datasets:

        if test_dataset_name == 'chexpert':
            test_dataset = ChexpertTestDataset( args=args.config,
                                            source=os.path.join(args.config.data_root,test_dataset_name),
                                            preprocess=preprocess,
                                            )

        elif test_dataset_name =='brainmri':

            test_dataset = BrainMRITestDataset(
                                            args=args.config,
                                            source=os.path.join(args.config.data_root,test_dataset_name),
                                            preprocess=preprocess,
                                            )
        elif test_dataset_name =='busi':

            test_dataset = BusiTestDataset(
                                            args=args.config,
                                            source=os.path.join(args.config.data_root,test_dataset_name),
                                            preprocess=preprocess)
        else:
            raise NotImplementedError("dataset must in ['chexpert','busi','brainmri'] ")

        test_dataloader = DataLoader(test_dataset, batch_size=args.config.batch_size,num_workers=2)
        test_dataloaders[test_dataset_name]=test_dataloader
        best_record[test_dataset_name]=None

    logger.info("train data ({}) len {}".format(args.config.train_dataset,len(train_dataset)))

    for test_dataset_name in test_dataloaders:
        logger.info("test data ({}) len {}".format(test_dataset_name, len(test_dataloaders[test_dataset_name].dataset)))

    for task_name in args.config.anomaly_tasks:
        logger.info("anomaly syn task is {}, sampling probability is {}".format(task_name,args.config.anomaly_tasks[task_name]))

    for epoch in range(0, args.config.epoch):
        last_iter = epoch * len(train_dataloader)

        train_one_epoch(
            args,
            train_dataloader,
            optimizer,
            epoch,
            last_iter,
            logger,
            model,
            necker,
            adapter,
            prompt_maker,
            map_maker,
        )

        if scheduler is not None:   # [added] C6
            scheduler.step()
            logger.info("lr after epoch {}: {:.6f}".format(epoch + 1, optimizer.param_groups[0]['lr']))

        if (epoch+1) % args.config.val_freq_epoch == 0:

            # [added] with save_eval_outputs: one of the last 3 validations (the ones the tracker averages)
            last3 = save_eval and (epoch + 1) > args.config.epoch - 3 * args.config.val_freq_epoch
            results = validate(args,test_dataloaders, epoch,model, necker,adapter,prompt_maker,map_maker,
                               eval_dir=eval_dir, save_maps=save_eval and epoch + 1 == args.config.epoch,
                               memory_bank=memory_bank, scoring=scoring)
            save_flag = last3   # [added] original: False (only save when the test AUROC improves)

            for test_dataset_name in results:
                if best_record[test_dataset_name] is None:
                    if test_dataset_name=='busi':
                        best_record[test_dataset_name] = [results[test_dataset_name]["image-auroc"],
                                                          results[test_dataset_name]['pixel-auroc']]
                    else:
                        best_record[test_dataset_name] = [results[test_dataset_name]["image-auroc"]]

                    save_flag=True
                else:
                    if np.mean([results[test_dataset_name][key] for key in results[test_dataset_name]]) > np.mean(best_record[test_dataset_name]):
                        if test_dataset_name == 'busi':
                            best_record[test_dataset_name] = [results[test_dataset_name]["image-auroc"],
                                                              results[test_dataset_name]['pixel-auroc']]
                        else:
                            best_record[test_dataset_name] = [results[test_dataset_name]["image-auroc"]]
                        save_flag=True


                if test_dataset_name=='busi':
                    logger.info("({}): Epoch: {}, image auroc: {:.4f}, pixel_auroc: {:.4f},".format(test_dataset_name,
                                                                                                    epoch+1,
                                                                                                    results[test_dataset_name]["image-auroc"],
                                                                                                    results[test_dataset_name]['pixel-auroc']))
                else:
                    logger.info("({}): Epoch: {}, image auroc: {:.4f},".format(
                        test_dataset_name,
                        epoch+1,
                        results[test_dataset_name]["image-auroc"],
                    ))

            for test_dataset_name in results:
                if test_dataset_name == 'busi':
                    logger.info(
                        "({} best): image auroc: {:.4f}, pixel auroc: {:.4f},".format(
                            test_dataset_name,
                            best_record[test_dataset_name][0],
                            best_record[test_dataset_name][1],
                        ))
                else:
                    logger.info(
                        "({} best): image auroc: {:.4f},".format(
                            test_dataset_name,
                            best_record[test_dataset_name][0],
                        ))

            if save_flag:
                logger.info("save checkpoints in epoch: {}".format(epoch+1))
                torch.save({
                        "adapter_state_dict": adapter.state_dict(),
                        "prompt_state_dict": prompt_maker.prompt_learner.state_dict(),
                    }, os.path.join(args.config.save_root, 'checkpoints_{}.pkl'.format(epoch + 1)))


def train_one_epoch(
            args,
            train_dataloader,
            optimizer,
            epoch,
            start_iter,
            logger,
            clip_model,
            necker,
            adapter,
            prompt_maker,
            map_maker,
):

    loss_meter = AverageMeter(args.config.print_freq_step)

    focal_criterion = FocalLoss()
    dice_criterion = BinaryDiceLoss()

    adapter.train()
    prompt_maker.train()

    for i, input in enumerate(train_dataloader):
        curr_step = start_iter + i

        images = input['image'].to(clip_model.device)
        gt_mask = input['mask'].to(clip_model.device)

        with torch.no_grad():
            _, image_tokens = clip_model.encode_image(images,out_layers=args.config.layers_out)
            image_features = necker(image_tokens)

        vision_adapter_features = adapter(image_features)
        propmt_adapter_features = prompt_maker(vision_adapter_features)
        anomaly_map = map_maker(vision_adapter_features,propmt_adapter_features)

        loss = []

        loss.append(focal_criterion(anomaly_map,gt_mask))
        loss.append(dice_criterion(anomaly_map[:, 1, :, :],gt_mask))

        loss = torch.sum(torch.stack(loss))
        loss_meter.update(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (curr_step + 1) % args.config.print_freq_step == 0:
            logger.info(
                "Epoch: [{0}/{1}]\t"
                "Iter: [{2}/{3}]\t"
                "Loss {loss.val:.5f} ({loss.avg:.5f})\t"
                    .format(
                    epoch+1 ,
                    args.config.epoch,
                    curr_step + 1,
                    len(train_dataloader) * args.config.epoch,
                    loss=loss_meter,
                )
            )


def validate(args, test_dataloaders, epoch, clip_model, necker, adapter, prompt_maker, map_maker,
             eval_dir=None, save_maps=False, memory_bank=None, scoring=None):
    # [added, not in original code] eval_dir / save_maps are only set with `save_eval_outputs: true`;
    # memory_bank / scoring: C2 / C3 test-time scoring (None = original scoring)
    if scoring is None:
        scoring = dict(map='text', topk=None, weight=0.5, variants=[])
    w = scoring['weight']

    adapter.eval()
    prompt_maker.eval()
    results = {}

    for test_dataset_name in test_dataloaders:
        test_dataloader = test_dataloaders[test_dataset_name]

        anomaly_maps = []
        anomaly_gts = []

        image_scores = []
        image_labels = []

        text_maps, memory_maps = [], []                                       # [added] C2 / C3
        variant_scores = {v[0]: [] for v in scoring['variants']}

        with torch.no_grad():
            for i, input in enumerate(tqdm(test_dataloader,desc=test_dataset_name)):

                images = input['image'].to(clip_model.device)

                _, image_tokens = clip_model.encode_image(images, out_layers=args.config.layers_out)
                image_features = necker(image_tokens)
                vision_adapter_features = adapter(image_features)
                propmt_adapter_features = prompt_maker(vision_adapter_features)
                anomaly_map = map_maker(vision_adapter_features, propmt_adapter_features)

                B,_,H,W = anomaly_map.shape

                anomaly_map = anomaly_map[:,1,:,:]
                anomaly_gt = input['mask']

                # [added] C2: memory-bank map from the raw CLIP features; pick the run's main map
                maps = {'text': anomaly_map}
                if memory_bank is not None:
                    maps['memory'] = memory_anomaly_map(image_features, memory_bank, H)
                    maps['fused'] = (1 - w) * maps['text'] + w * maps['memory']
                    for _, kind, _, _, _, _ in scoring['variants']:   # C2 weight sweep ('fused:<w>')
                        if kind.startswith('fused:'):
                            wv = float(kind.split(':')[1])
                            maps[kind] = (1 - wv) * maps['text'] + wv * maps['memory']
                    text_maps.append(maps['text'].cpu().numpy())
                    memory_maps.append(maps['memory'].cpu().numpy())
                anomaly_map = maps[scoring['map']]   # original: text map

                anomaly_maps.append(anomaly_map.cpu().numpy())
                anomaly_gts.append(anomaly_gt.cpu().numpy())

                anomaly_score = image_score_from_map(anomaly_map, scoring['topk'])   # original: highest pixel

                image_scores.extend(anomaly_score.cpu().numpy().tolist())
                image_labels.extend(input['is_anomaly'].cpu().numpy().tolist())

                for name, map_kind, topk, _, _, _ in scoring['variants']:
                    variant_scores[name].extend(image_score_from_map(maps[map_kind], topk).cpu().numpy().tolist())

        metric = compute_imagewise_metrics(image_scores,image_labels)

        if test_dataset_name=='busi':
            metric.update(compute_pixelwise_metrics(anomaly_maps,anomaly_gts))

        # [added] score_ablation: the same trained model scored with every C2 / C3 variant
        if scoring['variants']:
            pixel_cache = {}
            for name, map_kind, _, _, _, _ in scoring['variants']:
                line = "({}) variant {}, Epoch: {}, image auroc: {:.4f}".format(
                    test_dataset_name, name, epoch + 1,
                    compute_imagewise_metrics(variant_scores[name], image_labels)["image-auroc"])
                if test_dataset_name == 'busi':
                    if map_kind not in pixel_cache:
                        if map_kind == scoring['map']:
                            pixel_cache[map_kind] = metric['pixel-auroc']
                        else:
                            if map_kind in ('text', 'memory'):
                                vmaps = {'text': text_maps, 'memory': memory_maps}[map_kind]
                            else:   # 'fused' or 'fused:<w>'
                                wv = float(map_kind.split(':')[1]) if ':' in map_kind else w
                                vmaps = [(1 - wv) * t + wv * m for t, m in zip(text_maps, memory_maps)]
                            pixel_cache[map_kind] = compute_pixelwise_metrics(vmaps, anomaly_gts)['pixel-auroc']
                    line += ", pixel_auroc: {:.4f}".format(pixel_cache[map_kind])
                logging.getLogger("logger").info(line)

        # [added, not in original code] raw outputs for later analysis (new metrics, ROC curves,
        # other image-score rules, figures) without re-training. Not used by training.
        if eval_dir is not None:
            out = dict(filenames=np.array([d['filename'] for d in test_dataloader.dataset.data_to_iterate]),
                       labels=np.array(image_labels), scores=np.array(image_scores, dtype=np.float32))
            for name in variant_scores:   # [added] C2 / C3 variant image scores
                out['scores_' + name] = np.array(variant_scores[name], dtype=np.float32)
            if save_maps:   # final epoch only; 112 x 112 to keep files small
                maps = torch.from_numpy(np.concatenate(anomaly_maps))[:, None]
                out['maps'] = F.interpolate(maps, size=112, mode='bilinear', align_corners=False)[:, 0].numpy().astype(np.float16)
                if memory_maps:   # [added] C2: memory-bank maps (fuse with the text maps offline)
                    mm = torch.from_numpy(np.concatenate(memory_maps))[:, None]
                    out['memory_maps'] = F.interpolate(mm, size=112, mode='bilinear', align_corners=False)[:, 0].numpy().astype(np.float16)
                    if scoring['map'] != 'text':
                        tm = torch.from_numpy(np.concatenate(text_maps))[:, None]
                        out['text_maps'] = F.interpolate(tm, size=112, mode='bilinear', align_corners=False)[:, 0].numpy().astype(np.float16)
                if test_dataset_name == 'busi':
                    gts = torch.from_numpy(np.concatenate(anomaly_gts)).float()[:, None]
                    out['gt_masks'] = (F.interpolate(gts, size=112, mode='nearest')[:, 0].numpy() > 0.5)
            np.savez_compressed(os.path.join(eval_dir, 'epoch{:03d}_{}.npz'.format(epoch + 1, test_dataset_name)), **out)

        results[test_dataset_name] = metric
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train MediCLIP")
    parser.add_argument("--config_path", type=str, default='config/brainmri.yaml', help="model configs")
    parser.add_argument("--k_shot", type=int, default=16, help="normal image number")
    # [added, not in original code] feature flag: omit to keep the original unseeded behaviour
    parser.add_argument("--seed", type=int, default=None, help="fix all random seeds (off by default)")
    # [added, not in original code] smoke test: e.g. --epochs 5 (one validation) to check the code runs
    parser.add_argument("--epochs", type=int, default=None, help="override config epochs (quick code check)")
    args = parser.parse_args()
    torch.multiprocessing.set_start_method("spawn")
    main(args)