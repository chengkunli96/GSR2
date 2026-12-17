"""Camera-mounted light, inverse-square attenuation and split-sum shading."""

import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
from gs_ir.pbr import CubemapLight, get_brdf_lut


class Light(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.intensity = torch.nn.Parameter(torch.ones(3, device="cuda"))
        self.cube = CubemapLight(base_res=256).cuda()
        self.lut = get_brdf_lut().cuda()

    def forward(self, cam, model):
        self.cube.build_mips()
        n = F.normalize(model["normal"]) @ cam.view[:3, :3]
        delta = cam.center - model["xyz"]
        # Preserve the direction convention of the archived GSR2 experiments.
        v = F.normalize(delta)
        cosine = (n * v).sum(-1, keepdim=True)
        reflection = 2 * cosine.clamp_min(0) * n - v
        albedo = model["albedo"].sigmoid()
        roughness = model["roughness"].sigmoid()
        metallic = model["metallic"].sigmoid()

        diffuse = dr.texture(
            self.cube.diffuse[None],
            n[None, None].contiguous(),
            filter_mode="linear",
            boundary_mode="cube",
        )[0, 0]
        uv = torch.cat([cosine.clamp(1e-4, 1), roughness], dim=1)
        fg = dr.texture(self.lut, uv[None, None], filter_mode="linear", boundary_mode="clamp")[0, 0]
        levels = [x[None] for x in self.cube.specular]
        specular = dr.texture(
            levels[0],
            reflection[None, None].contiguous(),
            mip=levels[1:],
            mip_level_bias=self.cube.get_mip(roughness)[None, None, :, 0],
            filter_mode="linear-mipmap-linear",
            boundary_mode="cube",
        )[0, 0]
        f0 = 0.04 * (1 - metallic) + albedo * metallic
        brdf = albedo * diffuse + specular * (f0 * fg[:, :1] + fg[:, 1:])
        distance = delta.norm(dim=1, keepdim=True)
        falloff = torch.where(distance >= 1e-5, 1 / (distance.square() + 1e-5), 1e-5)
        return brdf * (self.intensity * falloff)
