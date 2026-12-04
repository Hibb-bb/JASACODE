"""Small CPU checks for the final metric, sampling, and portable commands."""
import dataclasses
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from data import get_graph_family, compile_template_from_structure, init_graph_params_uniform
from utils.evaluate import EvalSpec, evaluate_tv_over_context_with_baselines
from utils.kl_metrics import binary_kl_metrics, kl_divergence_safe
from .settings import PROJECT
from .train import command
from .plot import validate

class ConstantModel(torch.nn.Module):
    def forward(self, x): return torch.full((len(x),), -.4, device=x.device)

class ProtocolTest(unittest.TestCase):
    def test_long_context_preserves_weights_and_short_predictions(self):
        from model import NonCausalGPT2BinaryHead
        from .evaluate import extend_context
        torch.manual_seed(12)
        model=NonCausalGPT2BinaryHead(input_dim=8,n_embd=16,n_layer=1,n_head=2,
                                     dropout=0,max_seq_len=5).eval()
        x=torch.zeros(2,5,8)
        weights={n:p.detach().clone() for n,p in model.named_parameters()}
        with torch.no_grad(): before=model(x)
        extend_context(model,9)
        with torch.no_grad():
            torch.testing.assert_close(model(x),before,rtol=0,atol=1e-6)
            self.assertTrue(torch.isfinite(model(torch.zeros(2,9,8))).all())
        for n,p in model.named_parameters(): torch.testing.assert_close(p,weights[n],rtol=0,atol=0)

    def test_baseline_only_projection(self):
        p=np.array([.2,.3,.4]); q=np.array([0.,1.,np.nan])
        got=binary_kl_metrics(p,dict(model=q,naive=q),baseline_eps=.01)
        expected=.2*np.log(.2/.01)+.8*np.log(.8/.99)
        self.assertAlmostEqual(got['kl_naive'][0],expected)
        np.testing.assert_allclose(got['kl_model'],kl_divergence_safe(p,q))
        self.assertAlmostEqual(got['kl_naive'][2],.4*np.log(.4/.5)+.6*np.log(.6/.5))

    def test_microbatch_and_raw_retention(self):
        graph=get_graph_family('paper',7,42)[0][0]
        tpl=compile_template_from_structure(graph)
        params=init_graph_params_uniform(tpl,9,12)
        with tempfile.TemporaryDirectory(dir=PROJECT/'.tmp') as d:
            paths=[Path(d)/'one.csv',Path(d)/'two.csv']
            spec=EvalSpec(context_lens=[1,3],num_episodes=9,seed=3,device='cpu',infer_batch_size=5,
                          summary_only=True,include_kl=True,baseline_kl_eps=.01)
            for path, micro in zip(paths,[None,2]):
                evaluate_tv_over_context_with_baselines(ConstantModel(),tpl,params,
                    dataclasses.replace(spec,output_csv=str(path),forward_batch_size=micro),
                    union_parent_idx=[np.arange(j) for j in range(7)])
            pd.testing.assert_frame_equal(pd.read_csv(paths[0]),pd.read_csv(paths[1]))
            raw=pd.read_csv(Path(d)/'two_predictions.csv.gz')
            self.assertEqual(len(raw),2*7*9)
            self.assertTrue({'p_true','p_hat_model','count_naive','count_union_bayes'}.issubset(raw.columns))
            np.testing.assert_allclose(raw.kl_naive,raw.kl_union_bayes)
            for key in ['kl_model','kl_naive','kl_bayes']:
                expected=raw.groupby(['context_len','target_index'])[key].mean()
                actual=pd.read_csv(paths[1]).set_index(['context_len','target_index'])[key]
                np.testing.assert_allclose(actual.loc[expected.index],expected)

    def test_commands_and_published_table(self):
        from train_mixed import get_args as mixed_args
        from train_random_dag import get_args as random_args
        for suite in ['mixed7','disjoint7','random7','random10']:
            for arch in ['theory','gpt2']:
                cmd=command(suite,arch,1111,PROJECT/'.tmp/test-train',64,.001)
                args=(random_args if suite.startswith('random') else mixed_args)(cmd[2:])
                self.assertEqual(args.context_len,500)
                self.assertEqual(args.n_embd,(2*args.num_nodes+1)*2 if arch=='theory' else 256)
                self.assertEqual(args.train_step,50000)
        validate(pd.read_csv(PROJECT/'final_experiments/results/plotted_data.csv'))

if __name__=='__main__':
    (PROJECT/'.tmp').mkdir(exist_ok=True)
    torch.set_num_threads(1)
    unittest.main()
