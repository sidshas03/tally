#!/usr/bin/env bash
# Downloads every raw source into its own directory and verifies checksums.
set -euo pipefail
cd "$(dirname "$0")/../data"
mkdir -p raw/olist raw/berka raw/bcb
curl -fsSL -o raw/olist/olist.zip "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
(cd raw/olist && unzip -oq olist.zip && rm olist.zip)
curl -fsSL -o raw/berka/data_berka.zip "https://web.archive.org/web/2019id_/http://sorry.vse.cz/~berka/challenge/pkdd1999/data_berka.zip"
(cd raw/berka && unzip -oq data_berka.zip && rm data_berka.zip)
B="https://olinda.bcb.gov.br/olinda/servico"
curl -fsS -o raw/bcb/ptax_usd_2016_2021.json "$B/PTAX/versao/v1/odata/CotacaoDolarPeriodo(dataInicial=@dataInicial,dataFinalCotacao=@dataFinalCotacao)?@dataInicial='01-01-2016'&@dataFinalCotacao='12-31-2021'&\$format=json&\$top=10000"
curl -fsS -o raw/bcb/mdr_from_2016q1.json "$B/MPV_DadosAbertos/versao/v1/odata/DESCONTODA(trimestre=@trimestre)?@trimestre='20161'&\$format=json&\$top=10000"
# BCB data is live and gets revised/extended, so only the frozen sources must match exactly
(cd raw && for f in olist/*.csv berka/*.asc; do echo "$(shasum -a 256 "$f" | cut -d' ' -f1)  $(basename "$f")"; done) > /tmp/tally_sums.txt
if grep -Fvxf SHA256SUMS /tmp/tally_sums.txt; then echo "checksum mismatch above" >&2; exit 1; fi
echo "raw data ok"
