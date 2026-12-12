<div align="center">

<img src="bob/config/logo.png" alt="Goofball GCO 1v1" width="300">

# Goofball GCO 1v1

**A Rocket League 1v1 bot that learned the whole game from one rule: score, don't concede.**

[![RLBot v5](https://img.shields.io/badge/RLBot-v5-4c8bf5?style=for-the-badge)](https://rlbot.org)
[![Mode](https://img.shields.io/badge/mode-1v1-ff7a00?style=for-the-badge)](#)
[![Trained](https://img.shields.io/badge/trained-~60%20years-8a2be2?style=for-the-badge)](#-60-years-of-rocket-league)
[![License](https://img.shields.io/badge/license-CC%20BY--NC%204.0-lightgrey?style=for-the-badge)](LICENSE)

</div>

---

<table align="center">
<tr>
<td align="center"><h2>28.4B</h2>steps of training</td>
<td align="center"><h2>~60 years</h2>of in-game time</td>
<td align="center"><h2>1</h2>reward: goals</td>
<td align="center"><h2>15</h2>decisions a second</td>
</tr>
</table>

## ⚽ Goals, and nothing else

Most bots are taught *how* to play: rewards for touching the ball, collecting boost, facing the right way, staying
on the ground. Goofball was taught none of that.

**GCO, Goal Concede Only.** Score a goal, get a reward. Concede one, lose it. That's the entire signal.

Everything you see it do (kickoffs, recoveries, boost management, shadowing, challenges, aerials) it worked out on its
own, because it turned out to win games.

## 🕰️ 60 years of Rocket League

Goofball makes 15 decisions every second of game time. It was trained for **28.4 billion** of them:

> 28,400,000,000 decisions ÷ 15 per second ≈ 1.9 billion seconds ≈ **60 years** of nonstop Rocket League

That's 60 years of 1v1s against itself, its past selves and other bots, run thousands of games at a time in RocketSim.

## 🧠 It adapts to you

Goofball keeps a **scouting report** on its opponent all match long: how often you touch the ball, fly, bump, demo,
sit back in net or carry the ball. A few minutes in, it knows what kind of player it's up against and plays to beat
*that* opponent, not an average one.

On top of that, every decision gets a second look. A short **rollout search** plays its best options a few ticks into
the future in a physics sim and picks the one it rates highest.

---

<div align="center">

Built for the [RLBot v5 botpack](https://github.com/RLBot/botpack) · packaged with [bob](https://github.com/RLBot/bob)

**CC BY-NC 4.0.** Free to play, share and learn from, with credit. **Not for sale, ever.** See [LICENSE](LICENSE).

Made by **Animentors**

</div>
