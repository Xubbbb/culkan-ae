"""What the experiments need from the GPU: fixed clocks, nobody else on it, and a look at the kernel log."""
import os
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path


def sudo():
    if os.geteuid() == 0:
        return []  # as in many containers, which may not even have sudo
    # With SUDO_ASKPASS, sudo can ask for the password without a terminal.
    return ["sudo", "-A"] if "SUDO_ASKPASS" in os.environ else ["sudo"]


def as_root(*command, **options):
    return subprocess.run([*sudo(), *map(str, command)], capture_output=True, text=True, **options)


def get_root():
    """Asks for the password once, if there is one. It then stays valid for as long as this program runs."""
    def has_root():
        return subprocess.run(["sudo", "-n", "true"], stderr=subprocess.DEVNULL).returncode == 0

    def refresh():
        while True:
            time.sleep(60)
            has_root()

    if not sudo():
        return
    if not has_root() and subprocess.run([*sudo(), "-v"]).returncode:
        raise SystemExit("The experiments need sudo. README.md says what for")
    threading.Thread(target=refresh, daemon=True).start()


def ask(question, kind="gpu"):
    answer = subprocess.run(["nvidia-smi", f"--query-{kind}={question}", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    return answer.stdout.strip()


class Card:
    """A graphics card. While it is entered, its clocks do not change.

    The paper's runs used the same clocks. Without fixed clocks, an RTX 4090 slows its memory down whenever it has little
    to do. Rendering alone can then be slower than rendering next to CUDA.
    """

    def __init__(self, folder, sm_clock, memory_clock=None):
        self.folder = folder  # how the folders of its results end
        self.sm_clock = sm_clock  # in MHz
        self.memory_clock = memory_clock  # None if the memory has only one

    def __enter__(self):
        # Without the persistence mode, the driver forgets the clocks as soon as no program uses the GPU.
        self.was_persistent = ask("persistence_mode") == "Enabled"
        settings = [["-pm", 1], ["-lgc", f"{self.sm_clock},{self.sm_clock}"]]
        if self.memory_clock:
            settings.append(["-lmc", f"{self.memory_clock},{self.memory_clock}"])
        for setting in settings:
            as_root("nvidia-smi", *setting, check=True)
        return self

    def __exit__(self, *_):
        as_root("nvidia-smi", "-rgc")
        if self.memory_clock:
            as_root("nvidia-smi", "-rmc")
        if not self.was_persistent:
            as_root("nvidia-smi", "-pm", 0)

    def clocks_are_right(self):
        sm, memory = map(int, ask("clocks.sm,clocks.mem").split(","))
        return sm == self.sm_clock and memory == (self.memory_clock or memory)

    def facts(self):
        """For the provenance of the results"""
        name, driver, memory_clock = map(str.strip, ask("name,driver_version,clocks.max.mem").split(","))
        return {"gpu": name, "driver": driver,
                "clocks_mhz": {"sm": self.sm_clock, "memory": self.memory_clock or int(memory_clock)}}

    def clock_and_power(self):
        """The SM clock in MHz and the power in W, on average over two seconds. If a GPU reaches its power limit, it
        cannot keep a fixed clock."""
        samples = []
        for _ in range(20):
            time.sleep(0.1)
            samples.append(self.clock_and_power_now())
        clock, power = map(statistics.mean, zip(*samples))
        return round(clock), round(power)

    def clock_and_power_now(self):
        return [float(value) for value in ask("clocks.sm,power.draw").split(",")]

    def is_in_use(self):
        return bool(ask("pid", kind="compute-apps"))

    def wait_until_idle(self):
        """Waits until no program has used the GPU for a while. One look is not enough, because somebody else may be
        between two runs of their own."""
        quiet = 0
        for _ in range(600):
            quiet = 0 if self.is_in_use() else quiet + 1
            if quiet == 3:
                return
            time.sleep(0.3)
        raise SystemExit("Another program is using the GPU")

    def errors(self):
        """NVIDIA's driver writes a line with "Xid" to the kernel log when the GPU has a problem. A program may not notice
        that, and end as if nothing had happened. Returns all of these lines. Other people may use the other GPUs of this
        computer, so those do not count."""
        address = ask("pci.bus_id").lower().removeprefix("0000").removesuffix(".0")  # The log says 0000:01:00.
        log = as_root("dmesg", check=True).stdout
        return [line for line in log.splitlines() if f"NVRM: Xid (PCI:{address})" in line]


class Jetson(Card):
    """The GPU of a Jetson. nvidia-smi knows little about it, but its kernel driver has files with the same facts."""

    FILES = Path("/sys/class/devfreq/17000000.gpu")

    def __init__(self, folder, sm_clock):
        super().__init__(folder, sm_clock)

    def __enter__(self):
        if int((self.FILES / "max_freq").read_text()) != self.sm_clock * 1e6:
            raise SystemExit("The Jetson is not in its fastest mode. Change that first: sudo nvpmodel -m 0")
        # Even the login screen draws its clock once a minute. That can delay our work by 10 ms.
        if subprocess.run(["systemctl", "is-active", "--quiet", "display-manager"]).returncode == 0:
            raise SystemExit("The desktop is running. Stop it first: sudo systemctl stop display-manager")
        self.clocks_before = Path(tempfile.mkdtemp()) / "clocks"
        as_root("jetson_clocks", "--store", self.clocks_before, check=True)
        as_root("jetson_clocks", check=True)  # This also fixes the clocks of the CPU and the memory.
        return self

    def __exit__(self, *_):
        as_root("jetson_clocks", "--restore", self.clocks_before)

    def clocks_are_right(self):
        return int((self.FILES / "cur_freq").read_text()) == self.sm_clock * 1e6

    def facts(self):
        return {"gpu": Path("/proc/device-tree/model").read_text().strip("\0 "), "driver": ask("driver_version"),
                "jetson_linux": Path("/etc/nv_tegra_release").read_text().splitlines()[0].strip("# "),
                "clocks_mhz": {"sm": self.sm_clock}}

    def clock_and_power_now(self):
        sensor = next(Path("/sys/bus/i2c/drivers/ina3221").glob("1-0040/hwmon/hwmon*"))  # of the GPU and the SoC
        volts, amperes = (int((sensor / file).read_text()) / 1000 for file in ("in1_input", "curr1_input"))
        return int((self.FILES / "cur_freq").read_text()) / 1e6, volts * amperes

    def is_in_use(self):
        return int((self.FILES / "device/load").read_text()) > 0

    def errors(self):
        log = as_root("dmesg", check=True).stdout
        return [line for line in log.splitlines() if "nvgpu" in line and ("ERR" in line or "timeout" in line)]


CARDS = {
    "NVIDIA GeForce RTX 4090": Card("rtx4090", 2100, 10501),
    "NVIDIA A800 80GB PCIe": Card("a800", 1410),
    "NVIDIA A800-SXM4-80GB": Card("a800", 1410),  # the same chip, with a higher power limit
    "Orin (nvgpu)": Jetson("orin", 1300.5),
}


def find():
    try:
        name = ask("name")
    except (FileNotFoundError, subprocess.CalledProcessError):
        raise SystemExit("nvidia-smi does not find a GPU here. Without one, only this works: python3 reproduce.py --paper") from None
    if name not in CARDS:
        raise SystemExit(f"There are no experiments for this GPU: {name}")
    return CARDS[name]
