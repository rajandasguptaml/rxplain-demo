# WHO essential medicines per drug class

`eml_by_atc3.json` lists, for each ATC level-3 drug class, the medicines on the **WHO Model List of Essential Medicines,
24th list (2025)**. The app shows them under each suggested class. It is built by `code/who_eml.py` from:

- The Excel export of the electronic EML (https://list.essentialmeds.org), downloaded 2026-12-21. Only the current
  recommendations (Status "Added") are used.
- `atc_supplement.csv`: ATC codes for 127 current EML medicines that the export leaves blank. Each was looked up in the
  WHO Collaborating Centre for Drug Statistics Methodology's ATC/DDD Index (atcddd.fhi.no) on 2026-12-21. Another 22
  current entries have no ATC code (e.g. devices, blood products, dental materials) and are left out.

## Licence (different from the code)

The code in this repository is under the MIT licence. **The files in this folder are not.** They adapt a WHO work and
are shared under the same licence as the source, **CC BY-NC-SA 3.0 IGO**
(https://creativecommons.org/licenses/by-nc-sa/3.0/igo): non-commercial use only, with attribution, and adaptations
must use the same licence.

Source citation: The selection and use of essential medicines, 2025: WHO Model List of Essential Medicines, 24th list.
Geneva: World Health Organization; 2025. https://doi.org/10.2471/B09474. Licence: CC BY-NC-SA 3.0 IGO.

ATC codes: WHO Collaborating Centre for Drug Statistics Methodology, ATC/DDD Index (https://atcddd.fhi.no), consulted
2026-12-21.

This adaptation was not created by WHO. WHO does not endorse this tool or any product, and is not responsible for the
content or accuracy of this adaptation.

## Limits

- The WHO Model List is an international reference list. A medicine on it is not necessarily registered or
  available in Bangladesh or any other country.
- A medicine is listed under every class of its ATC codes, so a few appear in more than one class (e.g. aspirin under
  B01A and N02B).
- Medicine names and ATC codes are copied from WHO, including WHO's own coding choices.
