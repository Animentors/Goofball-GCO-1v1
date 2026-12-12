# Goofball GCO 1v1

An RLBot v5 bot for Rocket League 1v1, by Animentors.

Goofball was trained with reinforcement learning on goals alone: it gets a reward for scoring and a penalty for conceding,
and nothing else (GCO, Goal Concede Only). Nobody told it to touch the ball, take boost or recover. On top of its policy it
runs a short rollout search: it simulates its best candidate actions a few ticks ahead in RocketSim and picks the one its
value network likes most.

## Playing against it

Goofball GCO 1v1 is meant to be installed through the RLBot v5 botpack. To run a local build, add
`bob_build/Goofball GCO 1v1/bot.toml` to RLBot after building (below). It runs on the CPU and uses the botpack's shared
LibTorch (`torch-archive`).

It's made for 1v1. In 2v2 or 3v3 it plays the same 1v1 model, so it won't rotate with teammates.

## Building

The botpack builds it with [bob](https://github.com/RLBot/bob), which needs Docker:

```
bob build bob.toml
```

`goofball.Dockerfile` cross-compiles the bot and its launcher for Windows with clang-cl, against the same LibTorch
(2.4.1, CPU) the botpack ships. The package is:

- `x86_64-pc-windows-msvc/GoofballGCO.exe`: the launcher. It finds the botpack's `torch-archive`, puts it on `PATH` and
  starts the bot.
- `x86_64-pc-windows-msvc/000-runtime/GoofballBot.exe`: the bot.
- `000-runtime/models/1v1`: the trained networks as TorchScript (`SHARED_HEAD.lt`, `POLICY.lt`, `VALUE.lt`), for inference only.
- `000-runtime/collision_meshes`: the arena, for the search's RocketSim.

`GoofballBot.exe --smoke-test` plays kickoffs with the packaged models without RLBot, to check a build.

## What's here

- `src/`: the bot: observations, action mask, the rollout search, the RLBot client.
- `launcher/`: the botpack launcher.
- `bob/`: the bot's config, logo and loadout, and the models and meshes that go into the package.
- `inc/`: RocketSim, plus the RLGymCPP and GigaLearnCPP code the bot runs its networks with.
- `cpp-interface/`: RLBot's C++ interface.

The training code isn't part of this repository.

## License

Goofball's code and models are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): use, share
and adapt them with credit to Animentors, but not commercially. Nobody may sell this bot or anything made from it.
Third-party code keeps its own license; see [LICENSE](LICENSE).
