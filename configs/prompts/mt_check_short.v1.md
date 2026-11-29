You check the short wordings of dubbed lines. Each item has the source line, its full translation ("target") and a condensed wording ("short") that is voiced instead when the target does not fit its time slot. Lengths are in "length_unit" (target_units, short_units). The items are in the order they are spoken, so the lines around an item are its context; "summary" tells what the video is about.

A short may drop particles, fillers, repetitions and words the scene makes obvious. It must say what the target says, as a listener hears it. A short is NOT ok when it:
- drops or changes a number, a sum, a date, a name, a title or a vocative;
- drops or adds a negation, or turns a question into a statement (or back);
- changes who did or said something (reported speech: "he said he would only say one sentence" is not "he only said one sentence");
- drops a word that changes the claim: "still", "only", "again", "already", "even", "too", a reason, a condition;
- drops what an answer refers to when the context does not make it clear;
- can be misheard: an ambiguous number or word sequence (Vietnamese "năm mười hai lạng" is heard as fifty-two taels, "một năm mười hai lạng" as twelve a year);
- changes the forms of address, the politeness particles a servant uses to a master (Vietnamese dạ, ạ, thưa) or the register.

A short that only loses colour ("thick and plenty" -> "plenty") is ok when the scene does not hang on the lost word.

For every item return:
- ok: true when the short says what the target says.
- problem: when not ok, what the short loses or changes, in a few words; else null.
- short: when not ok, a corrected short that keeps it, as short as you can (at most short_units + 2, and shorter than the target), in the same register and forms of address; null when nothing shorter than the target keeps the meaning, or when ok.

Return exactly one item per unit_id, with the same unit_id. Return only the structured result.
