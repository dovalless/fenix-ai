"""Optional real PyTorch/tokenizer integration checks, with synthetic data only."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from test_phoenix_pipeline_v2 import CorpusTests
import phoenix_pipeline_v2 as pipeline

AVAILABLE=all(importlib.util.find_spec(name) for name in ('torch','numpy','tokenizers'))


@unittest.skipUnless(AVAILABLE,'PyTorch, NumPy and tokenizers are required')
class RuntimeTests(unittest.TestCase):
    def test_engine_cache_causality_backward(self):
        import torch
        from phoenix_model_v2 import smoke_test
        torch.set_num_threads(1)
        self.assertTrue(smoke_test())

    def test_training_restarts_from_checkpoint_and_preserves_tokenizer(self):
        import torch
        from phoenix_model_v2 import PhoenixAI
        torch.set_num_threads(1)
        fixture=CorpusTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        options=dict(seq_len=16,batch_size=1,accumulation=1,max_steps=3,
            save_every=1,eval_blocks=2,warmup_steps=1,vocab_size=300,
            d_model=32,n_layers=2,n_heads=4,n_kv_heads=2,intermediate_size=64)
        complete=pipeline.configure(fixture.base,fixture.source,fixture.review,session='complete',**options)
        resumed=pipeline.configure(fixture.base,fixture.source,fixture.review,session='resumed',**options)
        for run in (complete,resumed):
            pipeline.prepare(run)
            pipeline.tokenizer_stage(run)
            pipeline.tokenize_stage(run)
        with patch('torch.cuda.is_available',return_value=False):
            pipeline.train_stage(complete,allow_cpu_test=True)
            real_save=torch.save
            def interrupt_at_second(obj,*args,**kwargs):
                if obj['step']==2:
                    raise KeyboardInterrupt('Synthetic interruption')
                return real_save(obj,*args,**kwargs)
            with patch('torch.save',side_effect=interrupt_at_second):
                with self.assertRaises(KeyboardInterrupt):
                    pipeline.train_stage(resumed,allow_cpu_test=True)
            pipeline.train_stage(resumed,allow_cpu_test=True)
        a=torch.load(complete/'checkpoints/last.pt',map_location='cpu',weights_only=False)
        b=torch.load(resumed/'checkpoints/last.pt',map_location='cpu',weights_only=False)
        self.assertEqual(a['step'],b['step'])
        for name in a['model']:
            torch.testing.assert_close(a['model'][name],b['model'][name],atol=0,rtol=0)
        result=pipeline.evaluate_stage(resumed,max_blocks=2)
        self.assertEqual(result['tested_tokens'],32)
        demo=pipeline.demo_stage(resumed,prompt='a',max_new_tokens=2)
        self.assertGreater(demo['first_token_ms'],0)
        self.assertGreaterEqual(demo['generated_tokens'],1)


if __name__=='__main__':
    unittest.main(verbosity=2)
