import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from backend.cluster import Cluster


class FakeSource:
    simulation = True

    def snapshot(self):
        return {"reading": {"speed": 55, "rpm": 3100}, "simulation": True}


class ClusterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.web = Path(__file__).resolve().parents[1] / "web"
        self.cluster = Cluster(FakeSource(), self.web, self.folder)

    async def test_selection_and_run(self):
        c = self.cluster
        c.select("track")
        with self.assertRaises(HTTPException):
            c.select("not-found")
        await c.start()
        self.assertTrue(c.frame()["recording"])
        with self.assertRaises(HTTPException):
            await c.start()
        self.assertEqual(c.history(), [])
        await asyncio.sleep(.12)
        await c.stop()
        restored = Cluster(FakeSource(), self.web, self.folder)
        self.assertEqual(restored.current, "track")
        self.assertFalse(restored.active)
        run = restored.history()[0]
        self.assertTrue(run["simulation"])
        rows = restored.plot(run["id"])["rows"]
        self.assertGreaterEqual(len(rows), 2)
        self.assertEqual(rows[0][1:3], [55, 3100])

    async def test_long_run(self):
        with (self.folder / "1.jsonl").open("w") as stream:
            stream.write('{"id":1,"simulation":false}\n')
            for i in range(6000):
                sample = None if i == 3201 else {"speed": 90 if i == 910 else 30}
                stream.write(json.dumps([i/10, sample]) + "\n")
            stream.write('[600.0,')
        rows = self.cluster.plot(1)["rows"]
        self.assertLess(len(rows), 4800)
        self.assertEqual({r[1] for r in rows}, {30, 90, None})
        self.assertEqual(rows[-1][0], 599.9)
