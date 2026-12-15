# Die Cut Sheet Maker - ബാക്കെൻഡ് (ക്ലൗഡ് സെർവർ)

ഇത് ഒരു ചെറിയ Python സെർവർ ആണ്. ആപ്പ് ഇമേജ്/PDF അയക്കും, സെർവർ
1) 13x19 പ്രിൻ്റ് PDF (രജിസ്ട്രേഷൻ മാർക്ക് സഹിതം)
2) PLT കട്ട് ഫയൽ (മെഷീൻ ഫോർമാറ്റ്, Variant A)
3) ചുവന്ന കട്ട്-ലൈൻ പ്രൂഫ് PDF
ഉണ്ടാക്കി തിരിച്ച് തരും.

## ഘട്ടം 1 - ഫയലുകൾ GitHub-ൽ ഇടുക
1. github.com-ൽ ലോഗിൻ ചെയ്യൂ. പുതിയ repository ഉണ്ടാക്കൂ, പേര്: diecut-backend
2. ഈ zip-ൽ ഉള്ള ഫയലുകൾ എല്ലാം (app.py, dieprep.py, requirements.txt, Dockerfile, render.yaml) അതിൽ Upload ചെയ്യൂ.

## ഘട്ടം 2 - Render-ൽ ഡിപ്ലോയ് ചെയ്യുക
1. render.com-ൽ GitHub വെച്ച് ലോഗിൻ ചെയ്യൂ.
2. New + > Web Service > നിങ്ങളുടെ diecut-backend repository തിരഞ്ഞെടുക്കൂ.
3. Language: Docker. Plan: Free. Create Web Service അമർത്തൂ.
4. 5-10 മിനിറ്റ് കാത്തിരിക്കൂ. മുകളിൽ ഒരു ലിങ്ക് വരും, ഉദാ: https://diecut-backend-xxxx.onrender.com

## ഘട്ടം 3 - ടെസ്റ്റ്
ബ്രൗസറിൽ ആ ലിങ്കിൻ്റെ അവസാനം /health ചേർത്ത് തുറക്കൂ. {"ok":true,...} വന്നാൽ ശരിയാണ്.

## ശ്രദ്ധിക്കേണ്ടത്
- Free പ്ലാൻ കുറച്ച് നേരം ഉപയോഗിക്കാതിരുന്നാൽ ഉറങ്ങും. ആദ്യത്തെ അപേക്ഷയ്ക്ക് 30-60 സെക്കൻഡ് എടുക്കും.
- ഫയലുകൾ 1 മണിക്കൂറിന് ശേഷം സ്വയം മായും. ഡൗൺലോഡ് ഉടനെ ചെയ്യണം.
- PDF-ൽ മജന്ത (പിങ്ക്) കട്ട് ലൈൻ ഉണ്ടെങ്കിൽ അതാണ് കട്ട് ചെയ്യുന്നത്. ഇല്ലെങ്കിൽ ചിത്രത്തിൻ്റെ ഔട്ട്‌ലൈൻ എടുക്കും.

## API (ആപ്പിനുള്ളത്)
POST /process  (multipart/form-data)
  file (PDF/PNG/JPG), sheet_long_mm=482.6, sheet_short_mm=330.2,
  piece_w_mm (0 = ഒറിജിനൽ സൈസ്), copies (0 = പരമാവധി), gap_mm=3, border_mm=2,
  tick=1, cut_inner=0, rotate=1
Response: {ok, pieces, print_pdf, plt, proof_pdf, preview_png, warnings}
GET /health

ക്രമീകരിക്കാനുള്ള മൂല്യങ്ങൾ (മാർക്ക് സൈസ്, PLT ഹെഡർ മുതലായവ) dieprep.py-യുടെ തുടക്കത്തിൽ ഉണ്ട്.
