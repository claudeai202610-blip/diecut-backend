"""Die Cut Sheet Maker - Flask API.
POST /process  (multipart: file + settings)  ->  JSON with download links
GET  /files/<job>/<name>
GET  /health
"""
import os
import shutil
import time
import uuid

from flask import Flask, jsonify, request, send_from_directory, abort

import dieprep

JOBS_DIR = os.environ.get("JOBS_DIR", "/tmp/diecut_jobs")
MAX_MB = int(os.environ.get("MAX_MB", "25"))
JOB_TTL_S = int(os.environ.get("JOB_TTL_S", "3600"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
os.makedirs(JOBS_DIR, exist_ok=True)


@app.after_request
def cors(resp):                      # simple CORS (no extra library needed)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


def cleanup():
    now = time.time()
    for n in os.listdir(JOBS_DIR):
        p = os.path.join(JOBS_DIR, n)
        try:
            if now - os.path.getmtime(p) > JOB_TTL_S:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def num(name, default, lo=None, hi=None):
    v = request.form.get(name, "")
    try:
        x = float(v) if v != "" else default
    except ValueError:
        raise dieprep.PrepError("Bad value for %s" % name)
    if lo is not None and x < lo:
        raise dieprep.PrepError("%s must be at least %s" % (name, lo))
    if hi is not None and x > hi:
        raise dieprep.PrepError("%s must be at most %s" % (name, hi))
    return x


@app.route("/health")
def health():
    return jsonify(ok=True, time=int(time.time()))


@app.route("/process", methods=["POST", "OPTIONS"])
def process():
    if request.method == "OPTIONS":
        return ("", 204)
    cleanup()
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(ok=False, error="No file received."), 400
    head = f.stream.read(8)
    f.stream.seek(0)
    if head.startswith(b"%PDF"):
        kind, ext = "pdf", ".pdf"
    elif head.startswith(b"\x89PNG"):
        kind, ext = "image", ".png"
    elif head[:2] == b"\xff\xd8":
        kind, ext = "image", ".jpg"
    else:
        return jsonify(ok=False, error="Only PDF, PNG or JPG files are supported."), 400
    job = uuid.uuid4().hex[:12]
    jd = os.path.join(JOBS_DIR, job)
    os.makedirs(jd, exist_ok=True)
    src = os.path.join(jd, "input" + ext)
    f.save(src)
    try:
        res = dieprep.process(
            src, kind, jd,
            sheet_long=num("sheet_long_mm", dieprep.SHEET_LONG_MM, 100, 2000),
            sheet_short=num("sheet_short_mm", dieprep.SHEET_SHORT_MM, 100, 2000),
            piece_w_mm=num("piece_w_mm", 0, 0, 1500),
            copies=int(num("copies", 0, 0, 1000)),
            gap_mm=num("gap_mm", 3.0, 0.5, 30),
            border_mm=num("border_mm", 2.0, 0, 20),
            tick=request.form.get("tick", "1") not in ("0", "false", "off"),
            cut_inner=request.form.get("cut_inner", "0") in ("1", "true", "on"),
            rotate=request.form.get("rotate", "1") not in ("0", "false", "off"),
        )
    except dieprep.PrepError as e:
        shutil.rmtree(jd, ignore_errors=True)
        return jsonify(ok=False, error=str(e)), 422
    except Exception as e:           # never leak a stack trace to the phone
        shutil.rmtree(jd, ignore_errors=True)
        app.logger.exception("process failed")
        return jsonify(ok=False, error="Server error while preparing the sheet."), 500
    base = request.host_url.rstrip("/")
    if request.headers.get("X-Forwarded-Proto") == "https":
        base = base.replace("http://", "https://")
    res.update(ok=True, job=job,
               print_pdf="%s/files/%s/print.pdf" % (base, job),
               plt="%s/files/%s/cut.plt" % (base, job),
               proof_pdf="%s/files/%s/proof.pdf" % (base, job),
               preview_png="%s/files/%s/preview.png" % (base, job))
    return jsonify(res)


def _kind(head):
    if head.startswith(b"%PDF"):
        return "pdf", ".pdf"
    if head.startswith(b"\x89PNG"):
        return "image", ".png"
    if head[:2] == b"\xff\xd8":
        return "image", ".jpg"
    return None, None


@app.route("/process_multi", methods=["POST", "OPTIONS"])
def process_multi():
    """several designs on ONE sheet. multipart: file0..fileN, piece_w_mm_<i>, copies_<i> (0 = fill sheet)."""
    if request.method == "OPTIONS":
        return ("", 204)
    cleanup()
    job = uuid.uuid4().hex[:12]
    jd = os.path.join(JOBS_DIR, job)
    os.makedirs(jd, exist_ok=True)
    try:
        inputs = []
        for i in range(dieprep.MULTI_MAX_FILES + 1):
            f = request.files.get("file%d" % i)
            if f is None or not f.filename:
                break
            if i >= dieprep.MULTI_MAX_FILES:
                raise dieprep.PrepError("At most %d designs on one sheet." % dieprep.MULTI_MAX_FILES)
            head = f.stream.read(8)
            f.stream.seek(0)
            kind, ext = _kind(head)
            if kind is None:
                raise dieprep.PrepError("Only PDF, PNG or JPG files are supported.")
            src = os.path.join(jd, "input%d%s" % (i, ext))
            f.save(src)
            inputs.append({"path": src, "kind": kind,
                           "piece_w_mm": num("piece_w_mm_%d" % i, 0, 0, 1500),
                           "copies": int(num("copies_%d" % i, 0, 0, 1000))})
        if not inputs:
            raise dieprep.PrepError("No file received.")
        res = dieprep.process_multi(
            inputs, jd,
            sheet_long=num("sheet_long_mm", dieprep.SHEET_LONG_MM, 100, 2000),
            sheet_short=num("sheet_short_mm", dieprep.SHEET_SHORT_MM, 100, 2000),
            gap_mm=num("gap_mm", 3.0, 0.5, 30),
            border_mm=num("border_mm", 2.0, 0, 20),
            tick=request.form.get("tick", "1") not in ("0", "false", "off"),
            cut_inner=request.form.get("cut_inner", "0") in ("1", "true", "on"),
            rotate=request.form.get("rotate", "1") not in ("0", "false", "off"),
        )
    except dieprep.PrepError as e:
        shutil.rmtree(jd, ignore_errors=True)
        return jsonify(ok=False, error=str(e)), 422
    except Exception:
        shutil.rmtree(jd, ignore_errors=True)
        app.logger.exception("process_multi failed")
        return jsonify(ok=False, error="Server error while preparing the sheet."), 500
    for n in os.listdir(jd):                 # inputs are not needed any more
        if n.startswith("input"):
            try:
                os.remove(os.path.join(jd, n))
            except OSError:
                pass
    base = request.host_url.rstrip("/")
    if request.headers.get("X-Forwarded-Proto") == "https":
        base = base.replace("http://", "https://")
    res.update(ok=True, job=job,
               print_pdf="%s/files/%s/print.pdf" % (base, job),
               plt="%s/files/%s/cut.plt" % (base, job),
               proof_pdf="%s/files/%s/proof.pdf" % (base, job),
               preview_png="%s/files/%s/preview.png" % (base, job))
    return jsonify(res)


@app.route("/files/<job>/<name>")
def files(job, name):
    if name not in ("print.pdf", "cut.plt", "proof.pdf", "preview.png") or not job.isalnum():
        abort(404)
    names = {"print.pdf": "Sheet_13x19_PRINT_with_marks.pdf", "cut.plt": "Sheet_13x19_CUT.plt",
             "proof.pdf": "Sheet_13x19_PROOF_cutline_red.pdf", "preview.png": "preview.png"}
    return send_from_directory(os.path.join(JOBS_DIR, job), name, as_attachment=(name != "preview.png"),
                               download_name=names[name])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
