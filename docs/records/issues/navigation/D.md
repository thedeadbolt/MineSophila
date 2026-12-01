# Navigation D: Reinforcement learning

- **Status:** open
- **GitHub:** not yet
- **Parent:** [index](README.md)

**Idea.** Fine-tune the imitation-pretrained policy with reward for reaching the honey
(minus time and collisions). It is potentially the best, since the policy can discover
behaviour no teacher showed.

**Cost and risk.**
- It needs the game in the loop for every episode: thousands of episodes.
- Training is less stable than imitation.
- It works best from a policy that already half-works.

It is biologically grounded too: dopamine-gated learning in the mushroom body (#29).
