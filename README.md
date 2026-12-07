# Lokalni SKF RAG

Komandna aplikacija za pretragu SKF PDF dokumenata i odgovaranje pomoću lokalnih servisa Qdrant i Ollama. Glavni tok čine `app/ingest.py` i `app/rag_v3.py`; ostale skripte su raniji eksperimenti.

## Pokretanje

Potreban je Python 3.10+, Docker Compose i pokrenuta Ollama sa modelima `bge-m3:latest` i `qwen3:4b-instruct`. Primer pripreme iz korena projekta:

```bash
python3 -m venv app/.venv
app/.venv/bin/python -m pip install -r app/requirements.txt
docker compose -f docker/qdrant/docker-compose.yml up -d
ollama pull bge-m3:latest
ollama pull qwen3:4b-instruct
app/.venv/bin/python app/ingest.py
app/.venv/bin/python app/rag_v3.py -q 'What does the C3 suffix mean?'
```

Dok se nova kolekcija indeksira, postojeća kolekcija može se koristiti komandom `app/.venv/bin/python app/rag_v3.py --collection poslovna_dokumentacija_v2`.

Ako Ollama nije već pokrenuta, pokrenuti njen servis prema lokalnoj instalaciji. Ingestija po podrazumevanoj vrednosti čita PDF-ove iz `app/dokumenti`, nezavisno od radnog direktorijuma. Drugi folder zadaje se sa `--data-dir`. Prva obrada može dugo trajati i zahteva prostor za modele i vektore.

PDF dokumenti nisu uključeni u Git repozitorijum. Pre indeksiranja kopirajte odgovarajuće PDF fajlove u `app/dokumenti/`; lokalna Qdrant baza se takođe ne objavljuje.

## Podaci i ažuriranje

Glavni tok koristi novu kolekciju `skf_documents_v3`; ranija `poslovna_dokumentacija_v2` se ne menja. Nova kolekcija se mora prvo indeksirati. Za svaki PDF čuvaju se stranica PDF-a (broj u PDF pregledniku), redni broj segmenta, identitet dokumenta, verzija sadržaja i status. Dokument se identifikuje relativnom putanjom unutar ulaznog foldera: preimenovanje ili premeštanje predstavlja novi dokument. Uklanjanje PDF-a iz foldera ne uklanja ni deaktivira njegove prethodno indeksirane podatke.

Ponovno pokretanje preskače neizmenjenu aktivnu verziju. Nova verzija se upisuje kao neaktivna, a aktivira se nakon uspešnog upisa svih paketa; potom se deaktivira starija verzija istog identiteta. U slučaju prekida između aktiviranja i deaktiviranja može privremeno biti više aktivnih verzija; ponovite ingestiju da završite postupak. Ne pokretati više ingestija istovremeno. Stare i nepotpune verzije ostaju u bazi i zauzimaju prostor. Promenu pravila izdvajanja ili segmentiranja treba pratiti promenom `PIPELINE_VERSION` u `ingest.py`.

Ekstrakcija koristi tekstualni sloj PDF-a, bez OCR-a. Tabele, redosled teksta i skenirani dokumenti mogu zahtevati dodatnu obradu. Odgovor i citate treba proveriti prema originalnom dokumentu; aplikacija ne proverava automatski da li svaki citat zaista podržava tvrdnju.

## Provera

```bash
python3 -m unittest discover -s app/tests -v
app/.venv/bin/python app/evaluate_rag_v3.py --mode retrieval --limit 14
```

Prva komanda pokreće izolovane testove bez servisa. Druga zahteva pokrenute Qdrant i Ollama, indeksiranu novu kolekciju i embedding model. Za generisanje odgovora koristi se `--mode full`; rezultati se upisuju u fajlove iz trenutnog radnog direktorijuma, pa po potrebi zadajte `--output` da ne biste zamenili prethodne rezultate. Referentni skup je mali i automatske provere citata ne utvrđuju semantičku tačnost. Raniji rezultati u `app/` odnose se na staru kolekciju i raniji kod; nisu rezultat ponovljenog testa nove ingestije.

## Glavni radni folder i web interfejs

Glavni projekat je `/home/milutindjukanovic/ai_projects/rag/skf`. Funkcionalnosti web chata, DeepSeek integracije i pilot tabela prenete su iz `/var/www/rag`, koji ostaje arhivska kopija. Prethodni lokalni RAG sačuvan je u `app/backups/before-consolidation/`.

Pokretanje iz glavnog foldera:

```bash
python3 app.py --start
# Zaustavljanje:
python3 app.py --stop
```

Skripta upravlja serverom koji je sama pokrenula, a izlaz beleži u `app/logs/web-server.log`. Ako je server pokrenut direktno, zaustavite ga u tom terminalu. Skripta koristi Linux `/proc` za proveru identiteta procesa.

Otvorite http://localhost:8766 . Port se može podesiti u `app/.env`, npr. `SKF_CHAT_PORT=8766`, uz restart servera. Promenljiva okruženja `SKF_CHAT_PORT` ima prednost nad `.env`; kada nijedna nije podešena koristi se 8766. Server koristi aplikaciju iz svog roditeljskog foldera i kolekciju `skf_documents_v3`. Podrazumevan izbor u web interfejsu je DeepSeek; lokalni Qwen je dostupan u meniju. DeepSeek integracija je preneta, ali tajni ključ nije kopiran: za nju postavite `DEEPSEEK_API_KEY` u okruženju ili u lokalnom `app/.env`. Izbor DeepSeek šalje pitanje i odabrane izvode tom servisu; njegovo izvršavanje nije provereno tokom prenosa.

Pilot tabela je nezavisan od Qdranta: `app/skf_clearance_pilot.sqlite`, 120 zapisa, PDF strane 392 i 404, dve porodice i opseg 18 < d ≤ 200 mm. Primer pitanja: `zazor deep_groove_ball 30 mm C3`. Ovo nije opšta obrada svih PDF tabela. Strukturna provera ne potvrđuje tačnost pojedinačnih vrednosti prema PDF-u.

```bash
app/.venv/bin/python app/skf_validate_clearance.py --db app/skf_clearance_pilot.sqlite
```

### Prijava na web

Web zahteva prijavu; lokalni podaci za prijavu čuvaju se kao hash u `app/.auth.json`, koji se ne šalje u Git. U novoj instalaciji podesite ih komandom:

```bash
app/.venv/bin/python app/skf_chat/set_password.py
```

Posle promene lozinke restartujte server da bi se postojeće sesije poništile. Sesije traju do osam sati i čuvaju se u memoriji, pa restart zahteva ponovnu prijavu. Server je namenjen lokalnom pristupu preko HTTP-a na `127.0.0.1`; za javno objavljivanje potrebni su HTTPS i dodatne zaštite.

Citati poput `[S1]` u web odgovoru otvaraju odgovarajući PDF u novom tabu, na stranici navedenoj u legendi. Potrebno je da originalni PDF bude u `app/dokumenti/` pod istim imenom i da je korisnik prijavljen. Izvod može uključivati susedne stranice, pa sadržaj izvora treba proveriti.
