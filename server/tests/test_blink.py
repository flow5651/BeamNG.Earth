"""The mod's blink playback (three_dmr.blink.json -> roads.lua -> nightlights.lua): static checks that the
server's side-file name and fields and the mod's toggle (emissiveFactor/emissiveIntensityNits + flush/reload,
on state changes only) are wired the way threedmr.py writes them. The Python side of the file is covered by
test_threedmr.PbrEmissiveMaterialsTest."""

import os
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import threedmr  # noqa: E402

MOD = Path(__file__).resolve().parents[2] / "mod" / "beamng_earth"
LUA = MOD / "lua" / "ge" / "extensions" / "beamngEarth"


class BlinkLuaTest(unittest.TestCase):
    def setUp(self):
        self.roads = (LUA / "roads.lua").read_text(encoding="utf-8")
        self.night = (LUA / "nightlights.lua").read_text(encoding="utf-8")

    def test_roads_loads_the_blink_file_beside_the_custom_materials(self):
        rel = "/levels/beamng_earth/art/shapes/beamngEarth/" + threedmr.BLINK_FILE
        self.assertIn(rel, self.roads)
        self.assertRegex(self.roads, r"require\('beamngEarth/nightlights'\)\.setBlink\(")
        # reloaded when the file changes, like three_dmr.materials.json (not once per session)
        self.assertIn("customBlinkContent", self.roads)

    def test_nightlights_toggles_emissive_only_when_the_group_state_changes(self):
        self.assertIn("function M.setBlink(data)", self.night)
        # the same metadata contract the generator writes into glTF extras (hz/duty/seed/group/groups)
        for field in ("groups", "group", "hz", "duty", "seed", "factor", "nits"):
            self.assertRegex(self.night, r"\b" + field + r"\b")
        self.assertIn("emissiveFactor", self.night)
        self.assertIn("emissiveIntensityNits", self.night)
        # flush/reload once per state change (blinkShown guard), not every frame
        tick = re.search(r"local function tickBlink\(.*?\nend\n", self.night, re.S)
        self.assertIsNotNone(tick)
        body = tick.group(0)
        self.assertIn("if blinkShown[b.name] ~= on then", body)
        self.assertIn("m:flush()", body)
        self.assertIn("m:reload()", body)
        self.assertIn("blinkShown[b.name] = on", body)
        self.assertIn("#blinkList > 0 then tickBlink(now)", self.night)
        self.assertIn("blinkShown = {}", self.night)

    def test_blink_hash_matches_the_models_front_contract(self):
        # blinkLevel: rate jitter 0.6..1.4 from seed+group, phase from seed+group, a random state per slot by duty
        self.assertIn("0.6 + 0.8 * blinkHash(b.seed, b.group, 11)", self.night)
        self.assertIn("blinkHash(b.seed, b.group, 23) * 17.0", self.night)
        self.assertIn("blinkHash(b.seed, b.group, slot) < b.duty", self.night)


if __name__ == "__main__":
    unittest.main()
