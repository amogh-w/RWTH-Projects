from typing import Optional

import wandb


def init_wandb(entity: str, project: str, experiment: str, job_type: str = "train", config: Optional[dict] = None):
    """
    Initialize wandb for logging
    :param entity: The wandb user/team name
    :param project: The wandb project name
    :param experiment: The name of the experiment
    :param job_type: The type of job (train, eval, test, etc.)
    :param config: An optional configuration dictionary to log
    """

    wandb.init(
        name=experiment,
        project=project,
        entity=entity,
        job_type=job_type,
        config=config,
    )
