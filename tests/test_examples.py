"""Regression checks for shipped graphs, including subgraph boundaries."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Examples(unittest.TestCase):
    def test_examples(self):
        paths = sorted((ROOT / 'example_workflows').glob('*.json'))
        self.assertEqual([p.name[:2] for p in paths], [f'{i:02d}' for i in range(1, 9)])
        translated = json.loads((ROOT / 'locales/zh/nodeDefs.json').read_text(encoding='utf8'))
        for path in paths:
            with self.subTest(example=path.name):
                graph = json.loads(path.read_text(encoding='utf8'))
                if path.name[:2] <= '04':
                    self.assertIn('MossBridgeGenerate', [n['type'] for n in graph['nodes']])
                    continue
                for g in [graph] + graph.get('definitions', {}).get('subgraphs', []):
                    nodes = {n['id']: n for n in g['nodes']}
                    self.assertEqual(len(nodes), len(g['nodes']))
                    for node in nodes.values():
                        if node['type'].startswith('MossBridge'):
                            self.assertIn(node['type'], translated)
                    for link in g['links']:
                        if isinstance(link, dict):
                            link = [link[k] for k in ('id', 'origin_id', 'origin_slot',
                                                      'target_id', 'target_slot', 'type')]
                        num, source, output, target, slot, kind = link
                        if source == -10:
                            self.assertIn(num, g['inputs'][output]['linkIds'])
                        else:
                            self.assertIn(num, nodes[source]['outputs'][output]['links'])
                        if target == -20:
                            self.assertIn(num, g['outputs'][slot]['linkIds'])
                        else:
                            dest = nodes[target]['inputs'][slot]
                            self.assertEqual(num, dest['link'])
                            self.assertIn(dest['type'], (kind, '*'))
