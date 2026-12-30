
If compression thesis is true (at least as articulated as follows by [Ryan Greene](https://x.com/ryangr/status/2081213217691344906) and others), then intelligence is sprung mostly out of compressing existing data, not necessarily inventing something new from scratch. In other words, it is not necessarily a stroke of Archimedean brilliance but just extremely strong generalization to new ideas - you can formulate all RL agents as a form of optimal compression along with a form of expectimax reward optimization. The key question in my mind then, how does self-play work? If you have a game where you have two competing agents, how do they learn from iterative self-play where there doesn't seem to be any teacher or existing data distribution - the agent just gets better natively by playing with *itself*. One argument in my mind is that maybe the game itself contains some inherent form of compressed data that the agents themselves use - the agents by learning to play the game over and over again, and improving on each other, begin to compress how chess works into their latent model structure, such that they can entirely reconstruct correct play. But that in my opinion doesn't seem like a complete view of this - there must be some form of reward optimization, or agent intent to win, that causes the resultant learning to occur.

UPDATE: answered in part from the Twitter thread with Ryan Greene

---

[**Massive Multiscale Simulation: Running Humans On Your Laptop**](https://www.lesswrong.com/posts/y9ze2fgxeJtkhmWEC/massive-multiscale-simulation-running-humans-on-your-laptop)
- the TLDR of the argument is now you can get a perfectly accurate simulation of something with less atoms than in the original thing (a laptop GPU vs a human being), which seems wrong. nonetheless I think the spirit of it is correct.

---

Why is next token prediction so amenable to intelligence? Note an LLM can do more than just language, it can predict any next sequence of bits with the right setup (see iGPT, also multimodal LLMs that can process images, audio, video, etc.). So this suggests a generalizable pattern that is more broad than just language, but more fundamental to bit streams. Why this specifically?

Perhaps because this exactly emulates the pattern found in Solomonoff induction, wherein you are trying to predict the next bit given a sequence of bits. This is extremely generalizable because according to this form of induction, all possible explanations or hypotheses can be encoded into a bit sequence, so you literally have a universal predictor. Solomonoff induction is just sequence prediction, of which classification is just one formulation. See Marcus Hutter's notes: https://hutter1.net/ai/suaibook.pdf

![](assets/Open%20questions/Screenshot%202026-12-30%20at%2010.52.08%20AM.png)