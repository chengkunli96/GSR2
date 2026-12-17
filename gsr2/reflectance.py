"""Camera-mounted lighting and split-sum reflectance for N Gaussians."""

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

    def diffuse(self, normal):
        # Eq. 7. The convolution in build_mips includes Lambertian normalization.
        return dr.texture(
            self.cube.diffuse[None],
            normal[None, None].contiguous(),
            filter_mode="linear",
            boundary_mode="cube",
        )[0, 0]

    def specular(self, reflection, cosine, roughness, f0):
        """Eq. 8. Combine the prefiltered environment and two BRDF coefficients."""
        uv = torch.cat([cosine.clamp(1e-4, 1), roughness], dim=1)
        fg = dr.texture(self.lut, uv[None, None], filter_mode="linear", boundary_mode="clamp")[0, 0]
        levels = [level[None] for level in self.cube.specular]
        radiance = dr.texture(
            levels[0],
            reflection[None, None].contiguous(),
            mip=levels[1:],
            mip_level_bias=self.cube.get_mip(roughness)[None, None, :, 0],
            filter_mode="linear-mipmap-linear",
            boundary_mode="cube",
        )[0, 0]
        return radiance * (f0 * fg[:, :1] + fg[:, 1:])

    def forward(self, cam, model):
        """Return precomputed RGB [N, 3] for the same rasterizer as the SH branch."""
        if self.training:
            self.cube.build_mips()

        # Eqs. 1 and 3. The light moves with the camera.
        delta = cam.center - model["xyz"]
        distance = delta.norm(dim=1, keepdim=True)
        falloff = torch.where(distance >= 1e-5, 1 / (distance.square() + 1e-5), 1e-5)

        # Preserve the trained convention: camera-space normal, world-space view.
        # Back faces use a clamped cosine without an explicit specular mask.
        normal = F.normalize(model["normal"]) @ cam.view[:3, :3]
        view = F.normalize(delta)
        cosine = (normal * view).sum(-1, keepdim=True)
        reflection = 2 * cosine.clamp_min(0) * normal - view

        # Eq. 9 as implemented in the experiments. Metallicity controls F0.
        albedo = model["albedo"].sigmoid()
        roughness = model["roughness"].sigmoid()
        metallic = model["metallic"].sigmoid()
        f0 = 0.04 * (1 - metallic) + albedo * metallic
        diffuse = albedo * self.diffuse(normal)
        specular = self.specular(reflection, cosine, roughness, f0)
        return (diffuse + specular) * (self.intensity * falloff)
