"""Unit and integration tests for Farmer Profiles, Document Repository, and Context-Aware AI."""

import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from fastapi.testclient import TestClient
import fitz
import openpyxl

from backend.app.config import PROJECT_ROOT, Settings
from backend.app.conversation.manager import ConversationManager
from backend.app.main import create_app
from backend.app.pipeline import AppServices
from backend.app.services.documents.extractor import (
    DocumentExtractionError,
    extract_document_text,
)
from backend.app.services.documents.repository import DocumentRepository
from backend.app.services.documents.retriever import LocalDocumentRetriever
from backend.app.services.knowledge.kerala_farming import (
    LocalKeralaFarmingKnowledgeProvider,
)
from backend.app.services.profile.service import ProfileContextService
from backend.app.services.profile.sqlite_store import SQLiteProfileStore
from tests.test_voice_pipeline import FakeLLMProvider, FakeSTTProvider, FakeTTSProvider


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = fitz.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), page_text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    buf = io.BytesIO()
    p_xml = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _make_xlsx_bytes(rows: list[list[str]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "KeralaCrops"
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _build_env_app(
    tmp_dir: Path,
    *,
    stt=None,
    llm=None,
    tts=None,
    enable_kb: bool = False,
):
    db_path = tmp_dir / "profiles.db"
    kb_dir = tmp_dir / "knowledge_base"
    repo = DocumentRepository(kb_dir)
    retriever = LocalDocumentRetriever(repo, chunk_size=400, chunk_overlap=50)
    profile_service = ProfileContextService(SQLiteProfileStore(db_path))

    kb_provider = None
    if enable_kb:
        kb_provider = LocalKeralaFarmingKnowledgeProvider(
            PROJECT_ROOT / "knowledge_base" / "kerala_farming_kb.json"
        )

    settings = Settings(
        sarvam_api_key="test-sarvam",
        sarvam_stt_model="saaras:v3",
        sarvam_stt_language_code="unknown",
        sarvam_stt_mode="transcribe",
        sarvam_tts_model="bulbul:v3",
        sarvam_tts_speaker="kavya",
        sarvam_tts_language_code="ml-IN",
        sarvam_tts_codec="mp3",
        gemini_api_key="test-gemini",
        gemini_model="gemini-3.5-flash-lite",
        gemini_temperature=0.4,
        gemini_max_output_tokens=400,
        max_history_turns=6,
        max_audio_file_mb=5,
        api_timeout_seconds=10.0,
        frontend_origins=["http://localhost:8000"],
        knowledge_enabled=enable_kb,
        farmer_profile_enabled=True,
        profile_db_path=str(db_path),
        document_knowledge_enabled=True,
        document_knowledge_top_k=3,
        document_chunk_size=400,
        document_chunk_overlap=50,
        knowledge_base_dir=str(kb_dir),
    )
    services = AppServices(
        settings=settings,
        stt_provider=stt or FakeSTTProvider(),
        llm_provider=llm or FakeLLMProvider(),
        tts_provider=tts or FakeTTSProvider(),
        conversation_manager=ConversationManager(max_history_turns=6),
        knowledge_provider=kb_provider,
        profile_service=profile_service,
        document_retriever=retriever,
    )
    return create_app(custom_services=services), services


class FarmerProfileTests(unittest.TestCase):
    def test_profile_crud_multiple_farms_crops_and_restart_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app1, _ = _build_env_app(tmp_dir)
            client1 = TestClient(app1)

            # Create profile
            res = client1.post(
                "/api/profiles",
                json={
                    "name": "Rajan Nair",
                    "district": "Thrissur",
                    "panchayat": "Adat",
                    "village": "Puranattukara",
                    "preferred_language": "ml",
                },
            )
            self.assertEqual(res.status_code, 201)
            farmer_id = res.json()["profile"]["id"]

            # Add two farms
            f1 = client1.post(
                f"/api/profiles/{farmer_id}/farms",
                json={
                    "farm_name": "North Plot",
                    "total_land_area": 1.5,
                    "land_area_unit": "acre",
                    "soil_type": "Laterite",
                    "irrigation_availability": "Drip",
                    "water_source": "Open Well",
                    "farming_method": "organic",
                },
            )
            self.assertEqual(f1.status_code, 201)
            farm1_id = f1.json()["farm"]["id"]

            f2 = client1.post(
                f"/api/profiles/{farmer_id}/farms",
                json={
                    "farm_name": "Lowland Paddy",
                    "total_land_area": 80,
                    "land_area_unit": "cent",
                    "soil_type": "Alluvial",
                    "soil_ph": 5.4,
                    "farming_method": "mixed",
                },
            )
            self.assertEqual(f2.status_code, 201)
            farm2_id = f2.json()["farm"]["id"]

            # Add multiple crops
            c1 = client1.post(
                f"/api/farms/{farm1_id}/crops",
                json={
                    "crop_name": "Banana",
                    "crop_variety": "Nendran",
                    "cultivation_area": "0.5 acre",
                    "current_growth_stage": "Vegetative",
                },
            )
            self.assertEqual(c1.status_code, 201)
            crop1_id = c1.json()["crop"]["id"]

            c2 = client1.post(
                f"/api/farms/{farm1_id}/crops",
                json={"crop_name": "Coconut", "crop_variety": "WCT"},
            )
            self.assertEqual(c2.status_code, 201)

            c3 = client1.post(
                f"/api/farms/{farm2_id}/crops",
                json={"crop_name": "Paddy", "crop_variety": "Uma"},
            )
            self.assertEqual(c3.status_code, 201)

            # Update profile
            upd = client1.put(
                f"/api/profiles/{farmer_id}",
                json={"village": "Adat West"},
            )
            self.assertEqual(upd.status_code, 200)
            self.assertEqual(upd.json()["profile"]["village"], "Adat West")

            # Simulate application restart by creating a brand new app on same SQLite DB
            app2, _ = _build_env_app(tmp_dir)
            client2 = TestClient(app2)
            persisted = client2.get(f"/api/profiles/{farmer_id}")
            self.assertEqual(persisted.status_code, 200)
            prof = persisted.json()["profile"]
            self.assertEqual(prof["name"], "Rajan Nair")
            self.assertEqual(prof["village"], "Adat West")
            self.assertEqual(len(prof["farms"]), 2)
            self.assertEqual(len(prof["farms"][0]["crops"]), 2)
            self.assertEqual(len(prof["farms"][1]["crops"]), 1)

            # Delete crop & delete profile
            self.assertEqual(client2.delete(f"/api/crops/{crop1_id}").status_code, 200)
            self.assertEqual(client2.delete(f"/api/profiles/{farmer_id}").status_code, 200)
            self.assertEqual(client2.get(f"/api/profiles/{farmer_id}").status_code, 404)


class DocumentRepositoryAndRetrievalTests(unittest.TestCase):
    def test_extractors_and_error_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            pdf_path = tmp_dir / "guide.pdf"
            pdf_path.write_bytes(_make_pdf_bytes(["Banana Sigatoka leaf spot page 1"]))
            pdf_doc = extract_document_text(pdf_path)
            self.assertIn("Banana Sigatoka", pdf_doc.full_text)
            self.assertEqual(pdf_doc.sections[0].label, "Page 1")

            docx_path = tmp_dir / "guide.docx"
            docx_path.write_bytes(_make_docx_bytes(["Coconut bud rot management"]))
            docx_doc = extract_document_text(docx_path)
            self.assertIn("Coconut bud rot", docx_doc.full_text)

            csv_path = tmp_dir / "crops.csv"
            csv_path.write_text("crop,season\nPaddy,Virippu\n", encoding="utf-8")
            csv_doc = extract_document_text(csv_path)
            self.assertIn("Paddy", csv_doc.full_text)

            xlsx_path = tmp_dir / "schedule.xlsx"
            xlsx_path.write_bytes(_make_xlsx_bytes([["Crop", "Nutrient"], ["Banana", "Compost"]]))
            xlsx_doc = extract_document_text(xlsx_path)
            self.assertIn("Banana", xlsx_doc.full_text)

            bad_ext = tmp_dir / "program.exe"
            bad_ext.write_bytes(b"MZ")
            with self.assertRaises(DocumentExtractionError):
                extract_document_text(bad_ext)

            corrupt_pdf = tmp_dir / "broken.pdf"
            corrupt_pdf.write_bytes(b"NOT_A_REAL_PDF")
            with self.assertRaises(DocumentExtractionError):
                extract_document_text(corrupt_pdf)

    def test_repository_discovery_sync_dedup_pruning_and_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app, services = _build_env_app(tmp_dir)
            client = TestClient(app)
            repo = services.document_retriever.repository

            # Upload banana PDF via admin API
            banana_pdf = _make_pdf_bytes(
                [
                    "Kerala Agricultural University Banana Disease Guide. "
                    "When banana leaves are turning yellow with dark spots, Sigatoka leaf spot or nutrient deficiency may occur. "
                    "Remove infected lower leaves and improve field drainage."
                ]
            )
            up_res = client.post(
                "/api/admin/documents/upload",
                files={"file": ("banana_disease_guide.pdf", banana_pdf, "application/pdf")},
                data={
                    "category": "disease_management",
                    "title": "Banana Disease Management",
                    "crops": "banana",
                    "topics": "leaf yellowing, leaf spot, panama wilt",
                    "source": "Kerala Agricultural University",
                    "last_verified": "2026-10-15",
                },
            )
            self.assertEqual(up_res.status_code, 201)

            # Duplicate upload must be rejected
            dup_res = client.post(
                "/api/admin/documents/upload",
                files={"file": ("banana_copy.pdf", banana_pdf, "application/pdf")},
                data={"category": "crops"},
            )
            self.assertEqual(dup_res.status_code, 400)
            self.assertIn("Duplicate", dup_res.json()["detail"])

            # Drop a paddy PDF directly into knowledge_base/documents/crops/ and sync
            paddy_path = repo.documents_dir / "crops" / "paddy_calendar.pdf"
            paddy_path.write_bytes(
                _make_pdf_bytes(
                    [
                        "Paddy Virippu and Mundakan crop calendar in Kuttanad. "
                        "Leaf yellowing in rice seedlings due to nitrogen deficiency."
                    ]
                )
            )
            sync_res = client.post("/api/admin/documents/sync")
            self.assertEqual(sync_res.status_code, 200)
            self.assertEqual(sync_res.json()["total_indexed"], 2)

            # Both knowledge_index.json and knowledge_index.txt must exist and contain both docs
            idx_json = json.loads(repo.index_json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(idx_json["documents"]), 2)
            idx_txt = repo.index_txt_path.read_text(encoding="utf-8")
            self.assertIn("Banana Disease Management", idx_txt)
            self.assertIn("Paddy Calendar", idx_txt)

            # Retrieval check: banana question ranks banana doc above paddy doc
            hits = services.document_retriever.retrieve(
                "My banana leaves are turning yellow.", top_k=2
            )
            self.assertTrue(len(hits) >= 1)
            self.assertEqual(hits[0].title, "Banana Disease Management")
            self.assertEqual(hits[0].source, "Kerala Agricultural University")
            self.assertEqual(hits[0].page_or_section, "Page 1")

            # Remove paddy file on disk and re-sync -> must be pruned from index
            paddy_path.unlink()
            sync2 = client.post("/api/admin/documents/sync")
            self.assertEqual(sync2.status_code, 200)
            self.assertEqual(sync2.json()["total_indexed"], 1)
            self.assertEqual(len(sync2.json()["removed"]), 1)

            # Health check reflects document repository status
            health = client.get("/api/health").json()
            self.assertTrue(health["services"]["farmer_profile"]["configured"])
            self.assertTrue(health["services"]["document_repository"]["configured"])
            self.assertEqual(health["services"]["document_repository"]["registered_documents"], 1)


class ContextAwareIntegrationTests(unittest.TestCase):
    def test_profile_and_documents_integration_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            llm = FakeLLMProvider(reply="പ്രശ്നം: ഇലപ്പുള്ളി രോഗം.")
            stt = FakeSTTProvider(transcript="വാഴയുടെ ഇലയിൽ മഞ്ഞപ്പ് ഉണ്ട്")
            app, _ = _build_env_app(tmp_dir, stt=stt, llm=llm, enable_kb=True)
            client = TestClient(app)

            # Create farmer with banana & missing soil_ph
            p_res = client.post(
                "/api/profiles",
                json={
                    "name": "Meera",
                    "district": "Wayanad",
                    "preferred_language": "ml",
                    "farms": [
                        {
                            "farm_name": "Hill Plot",
                            "total_land_area": 2.0,
                            "land_area_unit": "acre",
                            "soil_type": "Laterite",
                            "farming_method": "organic",
                            "crops": [{"crop_name": "Banana", "crop_variety": "Nendran"}],
                        }
                    ],
                },
            )
            farmer_id = p_res.json()["profile"]["id"]

            # 1. Profile context WITHOUT documents
            res_profile_only = client.post(
                "/api/chat",
                json={
                    "message": "What fertilizer should I apply?",
                    "session_id": "s-prof-only",
                    "farmer_id": farmer_id,
                    "generate_audio": False,
                },
            )
            self.assertEqual(res_profile_only.status_code, 200)
            b1 = res_profile_only.json()
            self.assertTrue(b1["profile_context_used"])
            self.assertEqual(b1["document_sources"], [])
            self.assertIn("Missing profile fields (DO NOT assume or guess these): soil_ph", llm.seen_instructions[-1])

            # 1b. Unrelated general question should NOT force farm profile details
            res_general = client.post(
                "/api/chat",
                json={
                    "message": "What is the capital of India?",
                    "session_id": "s-general",
                    "farmer_id": farmer_id,
                    "generate_audio": False,
                },
            )
            self.assertFalse(res_general.json()["profile_context_used"])
            self.assertNotIn("FARMER PROFILE CONTEXT", llm.seen_instructions[-1])

            # Upload Banana PDF document
            banana_pdf = _make_pdf_bytes(
                [
                    "Kerala Banana Fertilizer and Leaf Yellowing Guide. "
                    "Use compost and neem cake for organic Nendran banana cultivation."
                ]
            )
            client.post(
                "/api/admin/documents/upload",
                files={"file": ("banana_guide.pdf", banana_pdf, "application/pdf")},
                data={
                    "category": "crops",
                    "title": "Kerala Banana Guide",
                    "crops": "banana",
                    "topics": "fertilizer, leaf yellowing",
                    "source": "KAU",
                },
            )

            # 2. Document retrieval WITHOUT farmer profile
            res_doc_only = client.post(
                "/api/chat",
                json={
                    "message": "Banana leaf yellowing fertilizer advice",
                    "session_id": "s-doc-only",
                    "generate_audio": False,
                },
            )
            b2 = res_doc_only.json()
            self.assertFalse(b2["profile_context_used"])
            self.assertEqual(len(b2["document_sources"]), 1)
            self.assertEqual(b2["document_sources"][0]["title"], "Kerala Banana Guide")

            # 3. Both profile AND documents together (Manglish + Malayalam + follow-up)
            res_both = client.post(
                "/api/chat",
                json={
                    "message": "Ente vazha ilayil manjap und, organic valam enthu idam?",
                    "session_id": "s-both",
                    "farmer_id": farmer_id,
                    "response_format": "problem_solution",
                    "generate_audio": False,
                },
            )
            b3 = res_both.json()
            self.assertTrue(b3["profile_context_used"])
            self.assertTrue(len(b3["document_sources"]) >= 1)
            self.assertEqual(b3["response_format"], "problem_solution")
            self.assertIn("FARMER PROFILE CONTEXT", llm.seen_instructions[-1])
            self.assertIn("RETRIEVED LOCAL AGRICULTURAL DOCUMENTS", llm.seen_instructions[-1])

            # Follow-up question retains crop/document context
            res_followup = client.post(
                "/api/chat",
                json={
                    "message": "What should I do next?",
                    "session_id": "s-both",
                    "farmer_id": farmer_id,
                    "response_format": "quick_voice",
                    "generate_audio": False,
                },
            )
            b4 = res_followup.json()
            self.assertTrue(b4["profile_context_used"])
            self.assertTrue(len(b4["document_sources"]) >= 1)

            # 4. No relevant document found case -> explicit prompt safeguard
            res_no_doc = client.post(
                "/api/chat",
                json={
                    "message": "Tell me about hydroponic saffron in Ladakh",
                    "session_id": "s-nodoc",
                    "generate_audio": False,
                },
            )
            self.assertEqual(res_no_doc.json()["document_sources"], [])
            self.assertIn("No local agricultural document", llm.seen_instructions[-1])

            # 5. Voice pipeline with farmer_id and response_format
            res_voice = client.post(
                "/api/voice",
                files={"file": ("voice.webm", b"AUDIO_BYTES", "audio/webm")},
                data={
                    "session_id": "s-voice",
                    "farmer_id": farmer_id,
                    "response_format": "crop_calendar",
                },
            )
            self.assertEqual(res_voice.status_code, 200)
            bv = res_voice.json()
            self.assertTrue(bv["profile_context_used"])
            self.assertEqual(bv["response_format"], "crop_calendar")
            self.assertIsNotNone(bv["audio_base64"])


if __name__ == "__main__":
    unittest.main()
