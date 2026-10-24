#!/usr/bin/env python3
"""
Check whether a multi-worker DataLoader over an on-the-fly ICL dataset yields
repeated batches. Prints a fingerprint of each of the first --num-batches
batches in the order the training loop would receive them.

--source main        MultiGraphICLSequenceDataset from a snapshot of main
                     (pass the snapshot directory as --repo-root)
--source random_dag  RandomDAGICLDataset from this branch
--source mixed       MixedGraphICLSequenceDataset from this branch
"""
import argparse
import hashlib
import sys
from pathlib import Path


def get_args():
    p = argparse.ArgumentParser(description="Detect repeated batches across DataLoader workers")
    p.add_argument("--source", required=True, choices=["main", "random_dag", "mixed"])
    p.add_argument("--repo-root", default=str(Path(__file__).resolve().parent))
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--num-batches", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--context-len", type=int, default=20)
    p.add_argument("--seed", type=int, default=1111)
    p.add_argument("--no-worker-seed", action="store_true",
                   help="--source mixed only: use the old shared-seed loader")
    return p.parse_args()


def build_dataset(args):
    import torch

    if args.source == "main":
        from data import (ICLBatchSpec, MultiGraphICLSequenceDataset,
                          compile_template_from_structure, get_tree, init_graph_params_uniform)
        template = compile_template_from_structure(get_tree())
        p1_list = init_graph_params_uniform(template, num_graphs=1000, seed=args.seed)
        spec = ICLBatchSpec(batch_graphs=args.batch_size, target_index=None,
                            num_example=args.context_len, device=None, dtype=torch.long)
        return MultiGraphICLSequenceDataset(template=template, p1_list=p1_list,
                                            seed=args.seed, spec=spec)

    if args.source == "random_dag":
        from data import RandomDAGBatchSpec, RandomDAGICLDataset
        spec = RandomDAGBatchSpec(batch_graphs=args.batch_size, num_nodes=5,
                                  num_example=args.context_len, dtype=torch.long)
        return RandomDAGICLDataset(seed=args.seed, spec=spec)

    from data import (MixedGraphICLSequenceDataset, MixedICLBatchSpec,
                      compile_template_from_structure, get_mixed_graph_structures,
                      get_structure_names, init_graph_params_uniform)
    templates = [compile_template_from_structure(bn)
                 for bn in get_mixed_graph_structures(seed=args.seed)]
    p1_lists = [init_graph_params_uniform(t, num_graphs=1000, seed=args.seed + i)
                for i, t in enumerate(templates)]
    spec = MixedICLBatchSpec(batch_graphs=args.batch_size, target_index=6,
                             num_example=args.context_len, device=None, dtype=torch.long)
    return MixedGraphICLSequenceDataset(templates=templates, p1_lists=p1_lists,
                                        structure_names=get_structure_names(),
                                        seed=args.seed, spec=spec,
                                        per_worker_seed=not args.no_worker_seed)


def fingerprint(batch):
    h = hashlib.sha1()
    h.update(batch["x"].numpy().tobytes())
    h.update(batch["y"].numpy().tobytes())
    return h.hexdigest()[:10]


def main():
    args = get_args()
    sys.path.insert(0, str(Path(args.repo_root).resolve()))
    import torch

    ds = build_dataset(args)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=args.num_workers)
    prints = []
    for step, batch in enumerate(loader, start=1):
        prints.append(fingerprint(batch))
        print(f"step {step}: batch {prints[-1]}  target node {int(batch['target_index'])}")
        if step == args.num_batches:
            break
    print(f"{args.source}, {args.num_workers} workers: "
          f"{len(set(prints))} distinct batches out of {len(prints)}")


if __name__ == "__main__":
    main()
