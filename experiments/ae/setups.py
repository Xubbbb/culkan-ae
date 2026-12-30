"""The setups that the experiments compare, and how a program starts in each of them.

The program that is measured is the same in all of them. Only environment variables are different, and whether
culkan-admin isolates it.
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Setup:
    share: bool = False  # Does CUDA run inside Vulkan's context?
    quota: int | None = None  # How many TPCs does CUDA get while the GPU also renders?
    isolated: bool = False  # Does graphics have to stay off these TPCs, even while they are free?

    @property
    def name(self):
        if not self.share:
            return "time-sharing"
        if self.quota is None:
            return "redirect-only"
        return f"q{self.quota}" + ("" if self.isolated else "-one-sided")


TIME_SHARING = Setup()
REDIRECT_ONLY = Setup(share=True)


def with_quota(tpcs):
    """CUDA gets these TPCs for itself."""
    return Setup(share=True, quota=tpcs, isolated=True)


def with_one_sided_quota(tpcs):
    """CUDA is limited to these TPCs, but graphics is not limited to the others."""
    return Setup(share=True, quota=tpcs)


class Culkan:
    """The library from the `culkan` repository."""

    def __init__(self, build):
        self.file = Path(build).resolve() / "src/platform/linux/libculkan.so.0"
        self.admin_tool = Path(build).resolve() / "tools/culkan-admin/culkan-admin"
        for file in (self.file, self.admin_tool):
            if not file.exists():
                raise SystemExit(f"There is no {file}. Build Culkan first")

    def environment(self, setup):
        if not setup.share:
            return {}
        quota = {} if setup.quota is None else {"CULKAN_QUOTA": str(setup.quota)}
        return {"LD_PRELOAD": str(self.file)} | quota
