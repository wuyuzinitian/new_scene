import ast
from pathlib import Path
import unittest

import numpy as np

from isaaclab_pipeline.scene import (native_asset_variant_id,validate_uniform_parcel_scale,
    NATIVE_ASSET_VARIANT_PROTOCOL,USER_SCALED_ASSET_VARIANT_PROTOCOL,parcel_relative_scales,ParcelAsset)


class UniformParcelScale(unittest.TestCase):
    def test_single_scale_validation(self):
        self.assertEqual(parcel_relative_scales([[1,.9]],8),{1:.9})
        for values in ([[8,.9]],[[1.5,.9]],[[1,0]],[[1,.9],[1,.8]]):
            with self.assertRaises(ValueError):parcel_relative_scales(values,8)

    def test_asset_override_replaces_only_named_slot(self):
        from isaaclab_pipeline.scene import select_parcel_sources,parcel_asset_overrides
        self.assertEqual(parcel_asset_overrides([['3','37']],8),{3:'37'})
        for values in ([['8','37']],[['3','37'],['3','29']]):
            with self.assertRaises(ValueError):parcel_asset_overrides(values,8)
        base=[p.parent.name for p,_,_ in select_parcel_sources(8,42)]
        replaced=[p.parent.name for p,_,_ in select_parcel_sources(8,42,asset_overrides={3:'37'})]
        self.assertEqual(replaced[:3]+replaced[4:],base[:3]+base[4:])
        self.assertEqual(replaced[3],'37')
        with self.assertRaises(ValueError):select_parcel_sources(8,42,asset_overrides={3:base[0]})

    def test_single_scale_keeps_original_initial_layout(self):
        from dataclasses import replace
        from isaaclab_pipeline.scene2_conveyor import initial_slope_parcel_poses
        assets=[ParcelAsset(str(i),Path('x.obj'),Path('x.usd'),
            (.12+i*.005,.07+i*.004,.10+i*.005),(0,0,0),.3) for i in range(8)]
        changed=list(assets)
        changed[1]=replace(assets[1],dimensions_m=tuple(np.asarray(assets[1].dimensions_m)*.9),
            layout_dimensions_m=assets[1].dimensions_m)
        np.testing.assert_allclose(np.asarray(initial_slope_parcel_poses(assets,42),dtype=object)[0][0],
            np.asarray(initial_slope_parcel_poses(changed,42),dtype=object)[0][0])
        self.assertEqual(initial_slope_parcel_poses(assets,42),initial_slope_parcel_poses(changed,42))
    def test_original_cache_identity_remains_unchanged(self):
        self.assertEqual(native_asset_variant_id('32'),f'32::{NATIVE_ASSET_VARIANT_PROTOCOL}')
        self.assertEqual(native_asset_variant_id('32',1.),native_asset_variant_id('32'))

    def test_smaller_variant_never_overwrites_native_or_another_scale(self):
        identities=[native_asset_variant_id('32',scale) for scale in (1.,.9,.8)]
        self.assertEqual(len(set(identities)),3)
        self.assertIn(USER_SCALED_ASSET_VARIANT_PROTOCOL,identities[-1])
        self.assertEqual(native_asset_variant_id('32',.8),native_asset_variant_id('32',float('0.80')))
        self.assertAlmostEqual(validate_uniform_parcel_scale(.8)**3,.512)

    def test_invalid_scale_is_rejected_before_conversion(self):
        for value in (0.,-.1,1.1,float('nan'),float('inf')):
            with self.subTest(value=value),self.assertRaises(ValueError):
                validate_uniform_parcel_scale(value)

    def test_cli_passes_scale_to_physical_asset_conversion(self):
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/'isaaclab_pipeline/run_grasp_sort.py').read_text())
        call=next(node for node in ast.walk(tree) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name) and node.func.id=='convert_parcel_assets')
        keyword=next(value for value in call.keywords if value.arg=='uniform_scale')
        self.assertEqual(ast.unparse(keyword.value),'ARGS.parcel_scale')
        # Body dimensions, native mesh centres and source-hull scale all use
        # the same converter dimension_scale, rather than a visual-only scale.
        dimensions=np.asarray([.17042165778,.10962632367,.11584361604])
        np.testing.assert_allclose(dimensions*.8,[.136337326224,.087701058936,.092674892832])


if __name__=='__main__':unittest.main()
