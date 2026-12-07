"""Self-check tests for SpeciLab web URL analyzer, AWS Bedrock fallback/mocking, and Markdown export."""

import os
import unittest
from unittest.mock import MagicMock, patch

from botocore.exceptions import ClientError

import app as inspector_app


class TestWebUrlInspector(unittest.TestCase):
    def setUp(self):
        inspector_app.app.config["TESTING"] = True
        self.client = inspector_app.app.test_client()
        self.created_exports: list[str] = []

    def tearDown(self):
        for fname in self.created_exports:
            path = os.path.join(inspector_app.EXPORT_DIR, fname)
            if os.path.exists(path):
                os.remove(path)

    def test_health_index_and_sample_site(self):
        res_health = self.client.get("/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertEqual(res_health.get_json(), {"status": "ok"})

        res_fav = self.client.get("/favicon.ico")
        self.assertEqual(res_fav.status_code, 204)

        res_index = self.client.get("/")
        self.assertEqual(res_index.status_code, 200)
        self.assertIn(b"SpeciLab", res_index.data)

        res_sample = self.client.get("/sample-site")
        self.assertEqual(res_sample.status_code, 200)
        self.assertIn(b"Fraunces", res_sample.data)

        res_banner = self.client.get("/sample-banner.png")
        self.assertEqual(res_banner.status_code, 200)
        self.assertEqual(res_banner.mimetype, "image/png")

    def test_rejects_empty_invalid_and_metadata_urls(self):
        res_empty = self.client.post("/api/analyze-url", json={"url": ""})
        self.assertEqual(res_empty.status_code, 400)

        res_scheme = self.client.post("/api/analyze-url", json={"url": "ftp://example.com"})
        self.assertEqual(res_scheme.status_code, 400)

        res_ssrf = self.client.post("/api/analyze-url", json={"url": "http://169.254.169.254/latest/meta-data/"})
        self.assertEqual(res_ssrf.status_code, 400)

    def test_analyze_sample_site_and_export_markdown(self):
        with patch.object(inspector_app, "_aws_session", return_value=(None, "us-east-1")):
            res = self.client.post("/api/analyze-url", json={"url": "http://127.0.0.1:5000/sample-site"})
            self.assertEqual(res.status_code, 200)
            data = res.get_json()

            self.created_exports.append(data["md_filename"])

            font_names = {f["name"] for f in data["fonts"]["detected"]}
            self.assertIn("Fraunces", font_names)
            self.assertIn("Plus Jakarta Sans", font_names)

            self.assertGreaterEqual(len(data["colors"]), 5)
            hex_set = {c["hex"] for c in data["colors"]}
            self.assertIn("#FAF7F2", hex_set)
            self.assertIn("#B45309", hex_set)

            self.assertEqual(data["design_style"]["source"], "heuristic_local")
            self.assertTrue(len(data["content"]["headings"]) >= 3)
            self.assertTrue(len(data["content"]["paragraphs"]) >= 2)
            self.assertTrue(len(data["images"]) >= 1)
            self.assertIn("# Laporan Analisis Desain & Konten Web:", data["markdown"])
            self.assertNotIn("\u2014", data["markdown"])

            res_dl = self.client.get(data["md_download_url"])
            self.assertEqual(res_dl.status_code, 200)
            self.assertIn("attachment", res_dl.headers.get("Content-Disposition", ""))
            self.assertIn(b"# Laporan Analisis Desain", res_dl.data)
            res_dl.close()

    def test_bedrock_success_and_access_denied_fallback(self):
        mock_rek = MagicMock()
        mock_rek.detect_text.return_value = {"TextDetections": []}

        mock_bedrock_ok = MagicMock()
        mock_bedrock_ok.converse.return_value = {
            "output": {
                "message": {
                    "content": [
                        {
                            "text": (
                                '{"archetype": "Editorial Arsip Hangat", '
                                '"summary": "Desain memadukan serif editorial dengan aksen terakota.", '
                                '"font_recommendations": ['
                                '{"name": "Fraunces", "category": "Editorial Serif", "reason": "Tajuk kontras hangat"},'
                                '{"name": "Plus Jakarta Sans", "category": "Sans-Serif", "reason": "Teks bersih"},'
                                '{"name": "IBM Plex Mono", "category": "Monospace", "reason": "Label teknis"}'
                                "]}"
                            )
                        }
                    ]
                }
            }
        }
        mock_session_ok = MagicMock()
        mock_session_ok.client.side_effect = lambda svc, **_kw: mock_rek if svc == "rekognition" else mock_bedrock_ok

        with patch.object(inspector_app, "_aws_session", return_value=(mock_session_ok, "us-east-1")):
            res_ok = self.client.post("/api/analyze-url", json={"url": "http://127.0.0.1:5000/sample-site"})
            self.assertEqual(res_ok.status_code, 200)
            data_ok = res_ok.get_json()
            self.created_exports.append(data_ok["md_filename"])
            self.assertEqual(data_ok["design_style"]["source"], "aws_bedrock")
            self.assertEqual(data_ok["design_style"]["archetype"], "Editorial Arsip Hangat")

        mock_bedrock_err = MagicMock()
        mock_bedrock_err.converse.side_effect = ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "Learner Lab restricted"}},
            "Converse",
        )
        mock_session_err = MagicMock()
        mock_session_err.client.side_effect = lambda svc, **_kw: mock_rek if svc == "rekognition" else mock_bedrock_err

        with patch.object(inspector_app, "_aws_session", return_value=(mock_session_err, "us-east-1")):
            res_fb = self.client.post("/api/analyze-url", json={"url": "http://127.0.0.1:5000/sample-site"})
            self.assertEqual(res_fb.status_code, 200)
            data_fb = res_fb.get_json()
            self.created_exports.append(data_fb["md_filename"])
            self.assertEqual(data_fb["design_style"]["source"], "heuristic_local")


if __name__ == "__main__":
    os.environ.setdefault("AWS_REGION", "us-east-1")
    unittest.main(verbosity=2)
