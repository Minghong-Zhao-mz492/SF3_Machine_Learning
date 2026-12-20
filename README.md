# Learning CartPole dynamics for feedback control

**Can a model with a low one-step error train a good controller?** In this Cambridge SF3 project (Easter Term 2026), I compared linear and sparse-kernel dynamics models, then evaluated the resulting control policies in the supplied CartPole simulator.

The kernel model predicted individual state changes well. The controller optimised on it still incurred a higher loss in the simulator than a controller optimised directly in that simulator.

## Two ways to evaluate a policy

Both policies below used a 40-step optimisation horizon (4 seconds). Lower loss is better. The ordering reverses when the same policies move from the learned model to the simulator.

| Policy optimised on | Loss in learned model | Loss in simulator |
| --- | ---: | ---: |
| Learned dynamics | **0.01608** | 0.02053 |
| Simulator dynamics | 0.03834 | **0.01246** |

[Recorded losses and policy weights](SF3_week_3_4/sf3_week3_task33_model_policy/logs/task33_model_vs_true_policy_eval.csv) · [Horizon comparison](SF3_week_3_4/sf3_week3_task33_model_policy/logs/task33_model_policy_horizon_sweep.csv)

![Two policies evaluated in the same simulator. The traces show pole angle, cart position and command over ten seconds.](SF3_week_3_4/sf3_week3_task33_model_policy/figures/task33_true_eval_model_vs_true_policy.png)

The figure shows a longer evaluation of both policies. Blue indicates the controller fitted on the learned dynamics. Orange indicates the controller fitted on the simulator. The `true` label in the logs refers to this simulator. The experiment used simulated trajectories throughout.

## When does the gap appear?

**The first second accounts for 98.2% of the ten-second cost gap.** On this near-upright start, the model-trained controller costs less on the first step. The second step reverses the ordering. By four seconds the cumulative gap has almost reached its final value.

[![Step costs in the first 1.5 seconds and the cumulative difference over ten seconds](SF3_week_3_4/sf3_week3_task33_model_policy/policy_gap.png)](SF3_week_3_4/sf3_week3_task33_model_policy/policy_gap.ipynb)

[Walk through the calculation](SF3_week_3_4/sf3_week3_task33_model_policy/policy_gap.ipynb) · [Python](SF3_week_3_4/sf3_week3_task33_model_policy/policy_gap.py) · [Tests](SF3_week_3_4/sf3_week3_task33_model_policy/test_policy_gap.py) · [Original policy experiment](SF3_week_3_4/SF3_week3_task33_model_based_policy.ipynb)

The [trajectory log](SF3_week_3_4/sf3_week3_task33_model_policy/logs/task33_true_eval_model_vs_true_policy.csv) records state loss. Adding the cost of the applied force recovers the four simulator means in the [summary](SF3_week_3_4/sf3_week3_task33_model_policy/logs/task33_model_vs_true_policy_eval.csv) to within 1e-12. The percentage compares signed cumulative differences for one start. The original search used simulator feedback to select the horizon.

This later, AI-assisted analysis reads the archived CSVs without retraining a controller. From the repository root, run the calculation and its eight checks with standard Python 3.

```sh
cd SF3_week_3_4/sf3_week3_task33_model_policy
python policy_gap.py
python -m unittest test_policy_gap
```

To regenerate the figure, run `python policy_gap.py --plot policy_gap.png` in the same folder with Matplotlib installed. The saved chart used Matplotlib 3.10.9.

## Reading guide

| Question | Where to look |
| --- | --- |
| How much does periodic angle encoding help? | [Kernel features](SF3%20Machine%20Learning/sf3_w2_task2_3_sincos_features.ipynb) and [held-out errors](SF3_week_3_4/sf3_w1_w2_repro/logs/week12_step2_model_summary_full.csv) |
| How does a commanded action change the dynamics? | [Action-conditioned model](SF3_week_3_4/SF3_week3_task31_action_conditioned_dynamics.ipynb) |
| How do policies trained in different models transfer? | [Simulator search](SF3_week_3_4/SF3_week3_task32_true_policy_search.ipynb) and [model-based search](SF3_week_3_4/SF3_week3_task33_model_based_policy.ipynb) |
| Which disturbances affect tracking? | [Noise experiments, nonlinear control and a small MPC study](SF3_week_3_4/SF3_week4_extensions_noise_nonlinear_mpc.ipynb) |

The [course simulator](SF3%20Machine%20Learning/cartpole.py) and project handout are teaching materials. The notebooks document the modelling, evaluation and controller experiments. The comparisons above use the archived results.

## Project Aim

The CartPole state is represented as

$$
X = [x, \dot{x}, \theta, \dot{\theta}],
$$

where $x$ is the cart position, $\dot{x}$ is the cart velocity, $\theta$ is the pole angle, and $\dot{\theta}$ is the angular velocity.

Most modelling tasks use the one-step state change as the supervised learning target.

$$
\Delta X = X(T) - X(0),
$$

where $T$ corresponds to one call of `performAction()`.

This target is useful because it removes the near-identity part of the short-time dynamics and makes the local state change easier to model.

## Repository Structure

The repository contains three main folders.

```text
SF3_Machine_Learning/
├── README.md
├── SF3 Machine Learning/
│   ├── SF3 handout.pdf
│   ├── cartpole.py
│   ├── data/
│   ├── figures/
│   ├── __pycache__/
│   ├── sf3_w1_task1_1_rollouts.ipynb
│   ├── sf3_w1_task1_2_state_change_scans.ipynb
│   ├── sf3_w1_task1_3_linear_model.ipynb
│   ├── sf3_w1_task1_4_linear_rollout.ipynb
│   ├── sf3_w2_task2_1_kernel_model.ipynb
│   ├── sf3_w2_task2_2_jax_hyperparams.ipynb
│   └── sf3_w2_task2_3_sincos_features.ipynb
│
├── SF3_pretraining/
│   ├── notebooks/
│   ├── figures/
│   └── experiment_log.md
└── SF3_week_3_4/
```

The folder `SF3 Machine Learning/` contains the main project work. It includes the project handout, the supplied `cartpole.py` simulator, generated data, report figures, and the main notebooks for Week 1 and Week 2 tasks.

The folder `SF3_pretraining/` contains preparatory toy experiments used before starting the main project tasks. These experiments cover basic regression, train/validation/test splitting, regularisation, Gaussian basis functions, PyTorch/JAX usage, and rollout-error behaviour. They are not part of the final model pipeline, but they document the learning process that supported the main project work.

The folder `SF3_week_3_4/` contains later notebooks covering the Week 1–2 review, action-conditioned dynamics, policy search and Week 4 extensions, together with saved figures and logs. These files document the saved experiments.

## Workflow

The modelling workflow uses separate training, validation and test sets.

1. generate or load CartPole simulator data
2. split data into training, validation, and test sets
3. fit model parameters on the training set
4. tune hyperparameters using validation error
5. reserve the test set for final checks
6. evaluate both one-step prediction error and recursive rollout behaviour.

A key lesson from the project is that low one-step mean squared error is not sufficient. A model can fit local transitions reasonably well but still fail when it is recursively rolled out over many time steps.

## Preliminary Toy Experiments

Before working through the main project tasks, I ran several toy experiments to explore the steps in model fitting and validation.

* linear regression
* ridge regularisation
* train/validation/test splitting
* Gaussian basis functions
* objective functions and gradients
* basic PyTorch usage
* basic JAX automatic differentiation
* rollout-error accumulation.

These experiments helped clarify the connection between regression, linear algebra, optimisation, and model validation.

## Simulation and linear modelling

The first stage focused on understanding the CartPole simulator and building a baseline linear model.

* generated zero-force CartPole trajectories using `cartpole.py`
* saved numerical trajectories and static figures
* analysed state-response maps of $X \mapsto \Delta X$
* studied how $\theta$ and $\dot{\theta}$ affect acceleration-related outputs
* fitted affine one-step models
* compared local prediction with recursive rollout
* observed that linear models can become qualitatively wrong over longer horizons.

One important issue was angle handling. The simulator angle can evolve continuously, while plotting or learned-model rollout may use a remapped angle. To improve reproducibility, raw simulator angles and remapped plotting/model angles were treated separately.

## Kernel models and periodic features

The second stage used nonlinear models to improve prediction accuracy.

The sparse Gaussian-kernel model has the form

$$
f(X) = \sum_i \alpha_i K(X, Z_i),
$$

where $Z_i$ are selected kernel centres and $\alpha_i$ are fitted coefficients.

* implemented sparse Gaussian-kernel regression
* constructed kernel matrices such as $K_{NM}$, $K_{MN}$, and $K_{MM}$
* solved the kernel system with `numpy.linalg.solve`
* tuned kernel length scales and regularisation using JAX and SciPy L-BFGS-B
* replaced raw $\theta$ with $\sin\theta$ and $\cos\theta$ to handle angular periodicity
* compared raw linear, sin/cos linear, and sin/cos kernel models
* evaluated models using one-step MSE, state scans, and rollout error.

The sin/cos kernel model gave the best aggregate performance, but it still accumulated error over longer open-loop rollouts.

## Technical Issues

| Issue                         | Effect                                            | Resolution                                                      |
| ----------------------------- | ------------------------------------------------- | --------------------------------------------------------------- |
| Jupyter animation unreliable  | animation was weak evidence for the report        | saved numerical arrays and static figures                       |
| angle remapping inconsistency | rollout plots could become non-reproducible       | separated raw simulator angle from remapped angle               |
| random data split             | repeated runs could give different figures        | saved split indices and fitted parameters                       |
| kernel tensor broadcasting    | possible silent shape errors                      | checked $N \times M$, $M \times N$, and $M \times M$ shapes     |
| L-BFGS-B interpretation       | unclear whether it behaved like gradient descent  | treated it as bounded quasi-Newton optimisation using gradients |
| rollout error accumulation    | low one-step MSE did not guarantee stable rollout | evaluated recursive rollout separately                          |

## From identification to control

The [full one-step comparison](SF3_week_3_4/sf3_w1_w2_repro/logs/week12_step2_model_summary_full.csv) gave standardised test MSEs of 0.2881 for raw linear regression, 0.2100 for a linear model with sine and cosine features, and 0.01258 for the kernel model with those features. The project then tested how well the learned dynamics carried over to control.

1. **Action range.** The training commands ranged from −20 to 20. The simulator saturates the force, so the corresponding physical range was about ±15.2 N. The [action-bin stress test](SF3_week_3_4/sf3_week3_task31_action_model/logs/task31_action_bin_stress_test.csv) checks extrapolation.
2. **Policy search.** The controller used state feedback. The [policy comparison](SF3_week_3_4/sf3_week3_task33_model_policy/logs/task33_model_vs_true_policy_eval.csv) evaluates both policies under the same dynamics. The [downward start](SF3_week_3_4/sf3_week3_task33_model_policy/logs/task33_downward_stress_summary.csv) is a separate stress case.
3. **Robustness.** Week 4 separated [observation, action and process noise](SF3_week_3_4/sf3_week4_extensions/logs/week4_noisy_policy_rollout_summary.csv), compared [linear and nonlinear policies](SF3_week_3_4/sf3_week4_extensions/logs/week4_nonlinear_policy_summary.csv) and included a [small receding-horizon experiment](SF3_week_3_4/sf3_week4_extensions/logs/week4_lightweight_mpc_summary.csv).

## Software

The project mainly uses Python and Jupyter notebooks.

* NumPy
* Matplotlib
* SciPy
* JAX
* PyTorch, mainly for preliminary toy experiments.

## Reproducibility Notes

Where possible, generated data, train/validation/test split indices, fitted parameters, and figures are saved. This is important because random splitting, refitting, or inconsistent angle remapping can otherwise lead to different plots.

AI assistance supported plot layout, figure formatting and report formatting. The original numerical results come from the project’s saved runs. The later analysis above derives the timing of the cost gap from those runs.

## References

* SF3 Machine Learning Project Information, Easter Term 2026.
* [JAX documentation](https://docs.jax.dev)
* [SciPy optimisation documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html)
* [NumPy documentation](https://numpy.org/doc/stable/)
