# utils/wandb_utils.py


def init_wandb(cfg, run_name):
    """Initialize Weights & Biases logging."""
    import wandb

    wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        name=run_name,
        config=vars(cfg),
    )
