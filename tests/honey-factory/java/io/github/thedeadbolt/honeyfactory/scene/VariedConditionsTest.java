package io.github.thedeadbolt.honeyfactory.scene;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.thedeadbolt.honeyfactory.contract.JsonFields;
import io.github.thedeadbolt.honeyfactory.contract.SceneSeeds;
import java.util.HashSet;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Dataset bias 11: the platform levels vary their floor and time of day by scene. */
class VariedConditionsTest {
	private static RecipeGenerator generator(SceneSpec spec) {
		return new RecipeGenerator(spec, ScenePreview.defaults().arena(), ScenePreview.defaults().target().allowedBlockStates(), ScenePreview.defaults().viewpoints(),
			ScenePreview.defaults().projection());
	}

	private static String floor(GeneratedScene scene) {
		return scene.plan().template().blocks().getFirst().state();
	}

	@ParameterizedTest
	@ValueSource(strings = {"level1", "level1b", "level2", "level3", "level4"})
	void presetsDrawTheFloorAndTimeOfDayPerScene(String preset) {
		RecipeGenerator generator = generator(ScenePresets.spec(preset));
		Set<String> floors = new HashSet<>();
		Set<Integer> times = new HashSet<>();
		for (int index = 0; index < 40; index++) {
			GeneratedScene scene = generator.scene(SceneSeeds.derive(13, index, 0), true);
			floors.add(floor(scene));
			times.add(scene.plan().timeOfDayTicks());
			assertTrue(scene.plan().timeOfDayTicks() >= 3000 && scene.plan().timeOfDayTicks() <= 9000, "daylight");
		}

		assertTrue(floors.size() >= 4, preset + " floors " + floors);
		assertTrue(floors.stream().noneMatch(BlockPalettes.DISTRACTORS::contains), "no honey-coloured floor");
		assertTrue(times.size() >= 10, preset + " times " + times.size());
	}

	@Test
	void aFixedFloorStaysFixed() {
		SceneSpec spec = SceneSpec.read(JsonFields.of(JsonFields.parseObject("""
			{"preset": "level1", "base": {"type": "platform", "floor": "minecraft:stone"}, "parts": [], "sight": "any",
			 "lighting": {"time_of_day_ticks": 6000, "weathers": ["clear"]}}
			""")), "level1");
		RecipeGenerator generator = generator(spec);
		for (int index = 0; index < 10; index++) {
			GeneratedScene scene = generator.scene(SceneSeeds.derive(13, index, 0), true);
			assertEquals("minecraft:stone", floor(scene));
			assertEquals(6000, scene.plan().timeOfDayTicks());
		}
	}
}
