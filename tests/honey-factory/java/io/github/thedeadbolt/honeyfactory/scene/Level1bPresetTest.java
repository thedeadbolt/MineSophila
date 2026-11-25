package io.github.thedeadbolt.honeyfactory.scene;

import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.contract.SceneSeeds;
import java.util.HashSet;
import java.util.Set;
import org.junit.jupiter.api.Test;

/** Dataset bias 3: a level-1 variant where presence is not "anything on the floor". */
class Level1bPresetTest {
	@Test
	void level1bAddsSparseNonHoneyBlocksSomeLookingLikeHoney() {
		SceneSpec spec = ScenePresets.spec("level1b");
		RecipeGenerator generator = new RecipeGenerator(spec, ScenePreview.defaults().arena(), ScenePreview.defaults().target().allowedBlockStates(),
			ScenePreview.defaults().viewpoints(), ScenePreview.defaults().projection());
		Set<String> materials = new HashSet<>();
		boolean lookalike = false;
		for (int index = 0; index < 40; index++) {
			GeneratedScene absent = generator.scene(SceneSeeds.derive(11, index, 0), false);
			int[] aim = absent.aimBlock();
			assertTrue(absent.plan().delta().size() >= 2, "scene " + index + ": an empty scene still has objects");
			for (Placement block : absent.plan().delta()) {
				assertTrue(Math.max(Math.abs(block.x() - aim[0]), Math.abs(block.z() - aim[2])) >= 3, "kept away from the honey's cell");
				materials.add(block.state());
				lookalike |= BlockPalettes.DISTRACTORS.contains(block.state());
			}
		}

		assertTrue(lookalike, "some objects look like honey");
		assertTrue(materials.size() >= 6, "varied objects: " + materials);
		assertTrue(ScenePresets.spec("level1").parts().isEmpty(), "level 1 itself is unchanged");
	}
}
