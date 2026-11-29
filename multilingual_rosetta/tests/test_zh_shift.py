"""Offline synthetic checks: split, preprocessing, pairing and interaction."""
from __future__ import annotations
import pathlib,sys,unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
from multilingual_rosetta.prepare_zh_shift import validate_variant_arrays,cache_provenance,validate_extra_provenance
from multilingual_rosetta.run_zh_shift import (source_pca_for_protocol,
    build_views,maps_equal_previous_A,hits_for_map,bootstrap_seed_query,comparison_summary)
from multilingual_rosetta.tune_visual_ot import (split_anchor_candidates,
    nested_training_anchor_indices,prepare_target)
from types import SimpleNamespace


class TestShift(unittest.TestCase):
    @staticmethod
    def fake():
        rng=np.random.default_rng(17)
        n_pair=35;n_pool=25;n_bank=20;n_test=11;ld=12;ed=12
        d={'l_pair':rng.normal(size=(n_pair,ld)).astype('float32'),
           'l_pool':rng.normal(size=(n_pool,ld)).astype('float32'),
           'e_pair':rng.normal(size=(n_pair,ed)).astype('float32'),
           'e_bridge':rng.normal(size=(24,ed)).astype('float32'),
           'e_bank':rng.normal(size=(n_bank,ed)).astype('float32'),
           'i_bank':rng.normal(size=(n_bank,ed)).astype('float32'),
           'i_fit':rng.normal(size=(27,ed)).astype('float32'),
           'e_pool':rng.normal(size=(24,ed)).astype('float32'),
           'e_test_ids':np.array([f't{i}' for i in range(n_test)]),
           'i_bank_ids':np.array([f'b{i}' for i in range(n_bank)]),
           'e_pair_ids':np.array([f'p{i}' for i in range(n_pair)]),
           'l_pair_ids':np.array([f'p{i}' for i in range(n_pair)]),
           'l_pool_ids':np.array([f'l{i}' for i in range(n_pool)])}
        aux={'pair_native':rng.normal(size=(n_pair,ld)).astype('float32'),
             'pool_mt':rng.normal(size=(n_pool,ld)).astype('float32'),
             'i_pair':rng.normal(size=(n_pair,ed)).astype('float32'),
             'pair_ids':d['l_pair_ids'].copy(),
             'pool_ids':d['l_pool_ids'].copy(),
             'i_pair_ids':d['e_pair_ids'].copy()}
        return d,aux

    def test_anchors_nested_and_held_out(self):
        train,val=split_anchor_candidates(1000,200,20261128)
        s={k:set(nested_training_anchor_indices(train,k,3)) for k in (10,25,50,100,200)}
        self.assertTrue(s[10]<s[25]<s[50]<s[100]<s[200])
        self.assertFalse(s[200]&set(val))

    def test_variant_ID_audits(self):
        d,aux=self.fake();validate_variant_arrays(d,aux)
        broken=dict(aux);broken['pool_ids']=aux['pool_ids'][::-1]
        with self.assertRaises(ValueError):validate_variant_arrays(d,broken)

    def test_pca_shared_fixed_and_A_reconstructed(self):
        d,aux=self.fake();train=np.arange(20);val=np.arange(20,30)
        a=SimpleNamespace(dim=5,pca_protocol='legacy')
        en_img=prepare_target(d,train,a.dim)
        p=source_pca_for_protocol(d,a,train,aux)
        v=build_views(d,aux,train,val,p,en_img)
        self.assertTrue(maps_equal_previous_A(d,v,p,en_img,train,val))
        self.assertEqual(v['source_val']['mt'].shape,(10,5))
        self.assertEqual(v['source_val']['native'].shape,(10,5))
        self.assertEqual(v['targets']['L-I'].shape,(10,5))
        # Only unpaired source pool features differ; anchors are invariant.
        self.assertEqual(v['x_pools']['mt'].shape,v['x_pools']['native'].shape)
        self.assertTrue(np.array_equal(v['x_pairs'],p.transform(d['l_pair'])))
        ck={'W':np.eye(5),'mean_x':np.zeros((1,5)),'mean_y':np.zeros((1,5))}
        for style in ('native','mt'):
            for direction in ('L-E','L-I'):
                h=hits_for_map(v,ck,style,direction)
                self.assertEqual(h['R@1'].shape,(10,))

    def test_balanced_pca_uses_mt_pool_and_no_val_anchors(self):
        d,aux=self.fake();train=np.arange(20)
        a=SimpleNamespace(dim=5,pca_protocol='balanced')
        p=source_pca_for_protocol(d,a,train,aux)
        self.assertEqual(p.proj.shape,(12,5))
        self.assertTrue(np.allclose(p.mean,np.concatenate([
            d['l_pair'][train],d['l_pool'],aux['pool_mt']],axis=0).mean(0)))

    def test_end_to_end_mocked_fitter(self):
        import tempfile,hashlib
        from unittest.mock import patch
        from multilingual_rosetta import run_zh_shift as module
        d,aux=self.fake()
        d['e_pool_ids']=np.array([f'e{i}' for i in range(24)])
        d['e_bank_ids']=np.array([f'b{i}' for i in range(20)])
        d['i_test_ids']=d['e_test_ids'].copy()
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td)
            work=root/'work';work.mkdir()
            np.savez_compressed(work/'features.npz',**d)
            raw=work/'raw';raw.mkdir()
            (raw/'flickr8kzhg.caption.txt').write_text('p0.jpg#0 test mt')
            (raw/'flickr8kzhc.caption.txt').write_text('p0.jpg#0 test native')
            (work/'model_revisions.json').write_text(__import__('json').dumps({
                'models':{'l':'shibing624/text2vec-base-chinese',
                          'e':'openai/clip-vit-base-patch32','i':'openai/clip-vit-base-patch32'},
                'revisions':{'l':'testshaL','e':'testshaE','i':'testshaE'}}))
            aux.update({k:np.asarray(v) for k,v in cache_provenance(work).items()})
            extra=root/'extra.npz';np.savez_compressed(extra,**aux)
            args=type('Args',(),{})()
            args.work=work;args.extra=extra;args.out=root/'out'
            args.budgets=[10];args.seeds=[0,1]
            args.dim=5;args.batch=20;args.initial_steps=2
            args.lambda_z=.5;args.clusters=2;args.restarts=1
            args.val_size=20;args.val_seed=20261128
            args.bootstrap=20;args.pca_protocol='legacy'
            def fake_fit(v,anchor_indices,seed,third_type,args):
                dim=v['x_pair'].shape[1]
                return {'W':np.eye(dim),'mean_x':v['x_pool'].mean(axis=0,keepdims=True),
                        'mean_y':v['e_pair'][anchor_indices].mean(axis=0,keepdims=True)}
            with patch.object(module,'fit_original',side_effect=fake_fit):
                module.run(args)
                # Repeat should use checkpoints, not call the fitter again.
                with patch.object(module,'fit_original',side_effect=AssertionError('unexpected refit')):
                    module.run(args)
            self.assertTrue((args.out/'paired_comparisons.csv').exists())
            self.assertTrue((args.out/'anchor_sets.json').exists())
            import csv
            with (args.out/'validation_results.csv').open() as f:
                rows=list(csv.DictReader(f))
            # 1 budget * 2 seeds * 2 pools * 3 methods * 2 styles * 2 directions.
            self.assertEqual(len(rows),48)
            with (args.out/'query_hits.csv').open() as f:
                qrows=list(csv.DictReader(f))
            self.assertEqual(len(qrows),48*20)
            # New settings must not silently resume an incompatible checkpoint.
            old=args.restarts
            args.restarts=old+1
            with self.assertRaisesRegex(ValueError,'protocol'):
                module.run(args)
            args.restarts=old
            # The embedding cache must be invalidated when raw caption text changes.
            (raw/'flickr8kzhc.caption.txt').write_text('p0.jpg#0 CHANGED native')
            with self.assertRaisesRegex(ValueError,'cache input mismatch'):
                module.run(args)

    def test_cache_provenance_revision_and_source_file(self):
        import tempfile,json
        with tempfile.TemporaryDirectory() as td:
            root=pathlib.Path(td);(root/'raw').mkdir()
            (root/'features.npz').write_bytes(b'origin')
            (root/'raw'/'flickr8kzhg.caption.txt').write_text('mt')
            (root/'raw'/'flickr8kzhc.caption.txt').write_text('native')
            (root/'model_revisions.json').write_text(json.dumps({
                'models':{'l':'shibing624/text2vec-base-chinese','e':'clip','i':'clip'},
                'revisions':{'l':'l1','e':'e1','i':'e1'}}))
            provenance={k:np.asarray(v) for k,v in cache_provenance(root).items()}
            self.assertTrue(validate_extra_provenance(root,provenance))
            (root/'raw'/'flickr8kzhg.caption.txt').write_text('mt changed')
            with self.assertRaises(ValueError):validate_extra_provenance(root,provenance)
            (root/'raw'/'flickr8kzhg.caption.txt').write_text('mt')
            (root/'model_revisions.json').write_text(json.dumps({
                'models':{'l':'shibing624/text2vec-base-chinese','e':'clip','i':'clip'},
                'revisions':{'l':'l2','e':'e1','i':'e1'}}))
            with self.assertRaises(ValueError):validate_extra_provenance(root,provenance)

    def test_paired_bootstrap_and_interaction(self):
        x=np.ones((3,20))
        value,ci=bootstrap_seed_query(x,seed=7,repeats=99)
        self.assertEqual(value,100.)
        self.assertTrue(np.allclose(ci,[100,100]))
        methods=('text_only','joint_visual','joint_caption')
        hits={}
        for style in ('mt','native'):
            for direction in ('L-E','L-I'):
                for pool in ('native','mt'):
                    for seed in (0,1):
                        for method in methods:
                            if method=='joint_visual': arr=(np.arange(10)<(7 if pool=='native' else 3))
                            elif method=='joint_caption':arr=(np.arange(10)<4)
                            else:arr=(np.arange(10)<5)
                            hits[(25,seed,pool,style,direction,method)]={'R@1':arr}
        out=comparison_summary(hits,[25],[0,1],99)
        inter=next(row for row in out if row['style']=='mt' and row['direction']=='L-E'
                   and row['pool']=='native-minus-mt')
        self.assertAlmostEqual(inter['delta_pp'],40.)

if __name__=='__main__':unittest.main()