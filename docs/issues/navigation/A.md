# Navigation A: Split perception and planning

- **Status:** in progress
- **GitHub:** not yet
- **Parent:** [index](README.md)

**Idea.** The learned network only sees; a small, deterministic controller decides.
- **Perception (learned):** a CNN on the fly-eye image. Per frame it reports whether the
  honey is in view, its bearing, and the free space around the fly (the clearance rays of
  ADR 0034, walls and drops). It is trained supervised on the ground-truth labels the clip
  caches already hold, not by imitating the teacher.
- **Navigation (rules):**
  - honey in view: steer toward it, slowing when the bearing is large;
  - honey lost recently: keep turning toward where it was, updated by the fly's own yaw;
  - otherwise explore: scan, then walk toward open space;
  - always: when a wall or drop is close ahead, turn toward the most open direction.

**Why.** It is how NeuroMechFly v2 builds its trained visual task (a CNN extracts object
direction and distance, a separate controller acts; Fig. 5) and how most robots navigate.
Every part can be tested on its own, and it does not need a copyable teacher (issue B).

**Done when.**
- Perception is scored offline: presence balanced accuracy, bearing error, clearance error.
- The controller is unit-tested on scripted senses.
- Live level 3 (20 scenes, turned 90°, filmed) beats the imitation CNN's 4/20. Level 1 is
  checked too, so it does not get worse than 19/20.
