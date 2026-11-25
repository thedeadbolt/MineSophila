package io.github.thedeadbolt.honeyfactory.scene;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class BlockPalettesTest {
	private static final List<List<String>> PALETTES = List.of(
		BlockPalettes.DISTRACTORS, BlockPalettes.SUPPORTS, BlockPalettes.FLOORS, BlockPalettes.CONCRETE, BlockPalettes.TEXTURED,
		BlockPalettes.STRUCTURES, BlockPalettes.FENCES, BlockPalettes.LEAVES, BlockPalettes.PLANTS, BlockPalettes.GROUND, BlockPalettes.TERRAIN_FILL
	);

	/**
	 * The arena check hashes what the world holds in canonical form, every property written
	 * out, against the plan's text. A block spelled without its properties in one palette
	 * (grass_block for grass_block[snowy=false]) fails every scene that draws it
	 * (WORLD_MISMATCH), so each block is spelled the same, canonically, everywhere.
	 */
	@Test
	void everyBlockIsSpelledTheSameInEveryPalette() {
		Map<String, String> spelling = new HashMap<>();
		for (List<String> palette : PALETTES) {
			for (String state : palette) {
				String block = state.contains("[") ? state.substring(0, state.indexOf('[')) : state;
				String first = spelling.putIfAbsent(block, state);
				assertEquals(first == null ? state : first, state, block + " is spelled two ways");
			}
		}
	}
}
