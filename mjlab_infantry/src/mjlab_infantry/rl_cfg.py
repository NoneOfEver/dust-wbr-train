"""RSL-RL PPO runner configs for Dust Infantry v0.1 in mjlab."""

from __future__ import annotations

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def infantry_ppo_runner_cfg(
    experiment_name: str = "dust_infantry_flat",
    max_iterations: int = 1500,
) -> RslRlOnPolicyRunnerCfg:
    """Recurrent GRU actor (implicit stair-climb phase recognizer) + privileged MLP critic."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            class_name="RNNModel",
            rnn_type="gru",
            rnn_hidden_dim=256,
            rnn_num_layers=1,
            hidden_dims=(256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.45,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            class_name="MLPModel",
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.0015,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name,
        logger="tensorboard",
        save_interval=50,
        num_steps_per_env=24,
        max_iterations=max_iterations,
        clip_actions=10.0,
    )
