# AdaptiveUI: an AI-based adaptive user interface

MSAI-631 Artificial Intelligence for Human-Computer Interaction, University of the Cumberlands
Author: Phaneendra Yerra

AdaptiveUI is a small workspace launcher (12 tools such as Email, Calendar, Reports and Analytics) that
changes its own interface at runtime based on how the person uses it. It starts from a static, non-adaptive
launcher (`baseline/index.html`) and adds four learned adaptations on top of it.

| Adaptation | AI technique | What the user sees |
|---|---|---|
| Next-tool prediction | Online ensemble of three experts (recency-weighted frequency, first-order Markov chain, time-of-day context) with weights learned by the Hedge / Bayesian mixture update | A "Suggested for you" split-menu row with the three most likely next tools, each with a "Why?" explanation |
| Expertise modeling | Rule-based user model over selection time (EMA), shortcut use, help requests and experience | Novice layout (descriptions, coaching banner) changes to an expert layout (compact tiles, keyboard shortcut badges) |
| Motor / ability adaptation | Near-miss click detection over a sliding window | Targets grow to 125% or 150% when the user often clicks just outside them |
| Presentation choice | Thompson sampling, two-armed Bernoulli bandit | Learns whether a separate suggestion row or in-place highlighting helps this user more |

Human control is built in: adaptation can be paused (falls back to the static interface), the interface
level can be set manually, learning can be reset, and the main grid never reorders, so spatial memory is preserved.
All learning stays in the browser (localStorage); nothing is sent to a server.

## Run it

No build step and no dependencies.

* Open `index.html` directly in a modern browser, or
* `npm start` (serves the folder on http://localhost:8080).

Click **Run demo session** to replay five simulated workdays and watch the interface adapt immediately.

## Test and evaluate

```bash
npm test          # 18 unit tests for the adaptive engine (Node.js 16+)
npm run simulate  # offline evaluation with four simulated personas -> results/
```

Simulation summary (top-3 hit rate of the suggestion row, average of four personas):

| Static | Frequency only | Markov only | Time of day only | AdaptiveUI ensemble |
|---|---|---|---|---|
| 20.1% | 36.6% | 64.7% | 63.8% | **76.2%** |

Full table: `results/simulation-results.md`.

## Project layout

```
index.html               adaptive interface
baseline/index.html      original static interface (version 0)
css/styles.css           styles; --scale and mode-* classes are driven by the models
js/adaptive-engine.js    UserModel, ExpertiseModel, MotorModel, ThompsonSampler (UMD: browser + Node)
js/app.js                UI wiring, event capture, explanations, persistence
tests/engine.test.js     unit tests
sim/simulate.js          simulated-user evaluation
results/                 simulation output
docs/screenshots/        screenshots used in the report
```

## References for the techniques

* Sears, A., & Shneiderman, B. (1994). Split menus. *ACM TOCHI, 1*(1), 27-51.
* Findlater, L., & McGrenere, J. (2004). A comparison of static, adaptive, and adaptable menus. *CHI 2004*.
* Gajos, K. Z., Wobbrock, J. O., & Weld, D. S. (2008). Ability-based interfaces for motor-impaired users. *CHI 2008*.
* Amershi, S., et al. (2019). Guidelines for human-AI interaction. *CHI 2019*.
* Russo, D. J., et al. (2018). A tutorial on Thompson sampling. *Foundations and Trends in Machine Learning, 11*(1).
* Marsaglia, G., & Tsang, W. W. (2000). A simple method for generating gamma variables. *ACM TOMS, 26*(3).

## License

MIT. See `LICENSE`.
