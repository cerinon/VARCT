import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
from run_mission import NAMES, prepare


class InputTests(unittest.TestCase):
    def test_zip_and_directory_agree(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root/'mission.zip'
            source = root/'source'/'02_Final_telemetry'
            source.mkdir(parents=True)
            with ZipFile(archive, 'w') as z:
                for name in NAMES:
                    payload = name.encode()
                    z.writestr('02_Final_telemetry/'+name, payload)
                    (source/name).write_bytes(payload)
                z.writestr('../outside.txt', 'ignored')
            a = prepare(archive, root/'zip_result')
            b = prepare(source.parent, root/'folder_result')
            self.assertEqual(a, b)
            self.assertEqual(set(a), set(NAMES))
            self.assertFalse((root/'outside.txt').exists())

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root/'mission.zip'
            with ZipFile(archive, 'w') as z:
                z.writestr('README.txt', 'not telemetry')
            with self.assertRaises(ValueError):
                prepare(archive, root/'output')

    def test_direct_telemetry_folder(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/'data'; folder.mkdir()
            for name in NAMES:
                (folder/name).write_bytes(b'test')
            self.assertEqual(len(prepare(folder, root/'copy')), len(NAMES))


if __name__ == '__main__':
    unittest.main()
