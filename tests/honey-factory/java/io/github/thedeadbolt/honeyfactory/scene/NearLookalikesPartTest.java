package io.github.thedeadbolt.honeyfactory.scene;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import io.github.thedeadbolt.honeyfactory.contract.SceneSeeds;
import org.junit.jupiter.api.Test;

/** Dataset bias 4: look-alikes beside the honey, the same with and without it. */
class NearLookalikesPartTest {
	private static SceneSpec spec(double fraction) {
		return SceneSpec.read(JsonFields.of(JsonFields.parseObject("""
			{"preset": "level1", "base": {"type": "platform", "floor": "minecraft:light_gray_concrete"},
			 "parts": [{"type": "near_lookalikes", "fraction": %s, "count": [1, 3], "radius": 1}], "sight": "any"}
			""".formatted(fraction))), "level1");
	}

	@Test
	void lookalikesStandBesideTheHoneyAndTheEmptyCell() {
		RecipeGenerator generator = new RecipeGenerator(spec(1.0), ScenePreview.defaults().arena(), ScenePreview.defaults().target().allowedBlockStates(),
			ScenePreview.defaults().viewpoints(), ScenePreview.defaults().projection());
		for (int index = 0; index < 20; index++) {
			SceneSeeds seeds = SceneSeeds.derive(5, index, 0);
			GeneratedScene present = generator.scene(seeds, true);
			GeneratedScene absent = generator.scene(seeds, false);
			Placement honey = present.plan().target();
			long beside = present.plan().delta().stream()
				.filter(p -> BlockPalettes.DISTRACTORS.contains(p.state()) && Math.max(Math.abs(p.x() - honey.x()), Math.abs(p.z() - honey.z())) == 1).count();
			assertTrue(beside >= 1, "scene " + index + ": a look-alike right beside the honey");
			long besideEmpty = absent.plan().delta().stream().filter(p -> BlockPalettes.DISTRACTORS.contains(p.state())).count();
			assertEquals(present.plan().delta().stream().filter(p -> BlockPalettes.DISTRACTORS.contains(p.state())).count(), besideEmpty, "the same look-alikes without the honey");
		}
	}

	@Test
	void theFractionSetsTheShareOfScenesWithLookalikes() {
		RecipeGenerator none = new RecipeGenerator(spec(0.0), ScenePreview.defaults().arena(), ScenePreview.defaults().target().allowedBlockStates(),
			ScenePreview.defaults().viewpoints(), ScenePreview.defaults().projection());
		RecipeGenerator half = new RecipeGenerator(spec(0.5), ScenePreview.defaults().arena(), ScenePreview.defaults().target().allowedBlockStates(),
			ScenePreview.defaults().viewpoints(), ScenePreview.defaults().projection());
		int withHalf = 0;
		for (int index = 0; index < 100; index++) {
			SceneSeeds seeds = SceneSeeds.derive(5, index, 0);
			assertTrue(none.scene(seeds, true).plan().delta().stream().noneMatch(p -> BlockPalettes.DISTRACTORS.contains(p.state())));
			withHalf += half.scene(seeds, true).plan().delta().stream().anyMatch(p -> BlockPalettes.DISTRACTORS.contains(p.state())) ? 1 : 0;
		}

		assertTrue(withHalf > 35 && withHalf < 65, "about half the scenes: " + withHalf);
	}
}
