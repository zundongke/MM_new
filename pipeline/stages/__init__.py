"""Pipeline stages.

Each stage module exposes:
    def run(cfg: dict, *, force: bool = False) -> dict[str, str]:
        Returns a dict of artifact-name -> absolute output path.
"""
