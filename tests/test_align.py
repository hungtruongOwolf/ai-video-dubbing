def test_cer_compares_numbers_spelled_out_in_the_language():
    import pytest

    pytest.importorskip("num2words")
    from dub.ops.align import cer, spell_numbers

    # M19: the TTS reads digits as words, the ASR may write words as digits
    ref = "Sau đó từ tháng tư năm 2022, tôi giữ chức"
    heard = "sau đó từ tháng tư năm hai nghìn không hai mươi hai tôi giữ chức"
    assert cer(ref, heard) > 0.5 and cer(ref, heard, "vi") < 0.15
    en = "Thirty-one million seven hundred eighty-nine thousand dong for home repairs"
    assert cer(en, "31,789,000 dong for home repairs", "en") < 0.1
    assert cer("lên hai mươi sáu phẩy chín", "lên 26,9", "vi") == 0.0
    # eval vi-documentary: Whisper put a space before the separators, num2words says "and"
    en = "Thirty-one million seven hundred eighty-nine thousand dong for home repairs."
    assert cer(en, "31 ,789 ,000 dong for home repairs.", "en") < 0.05
    gifts = "One thousand three hundred seventy-one gifts, worth 496,021,000 dong."
    assert cer(gifts, "1 ,371 gifts worth 496 ,021 ,000 dong.", "en") < 0.05
    assert cer("three hundred and seventy-one", "371", "en") == 0.0
    assert spell_numbers("1, 371", "en").count("one") == 2  # a list stays two numbers
    assert spell_numbers("không có số", "vi") == "không có số"
    # never worse than the plain rate, and unchanged without a language
    assert cer("năm 2022", "năm 2022", "vi") == 0.0
    assert cer(ref, heard, None) == cer(ref, heard)


def test_cer_takes_both_places_of_a_vietnamese_tone_as_one_word():
    from dub.ops.align import cer

    # M19: "khỏe"/"khoẻ", "hòa"/"hoà", "thủy"/"thuỷ" are one word in old and new spelling
    assert cer("Em cứ nghỉ ngơi cho khỏe.", "em cứ nghỉ ngơi cho khoẻ") == 0.0
    assert cer("Chị để chìa khóa, nhớ khóa cửa.", "chị để chìa khoá nhớ khoá cửa") == 0.0
    assert cer("Hòa bình, thủy thủ", "hoà bình thuỷ thủ") == 0.0
    # another tone, or another vowel, is still an error; "qu" and closed syllables untouched
    assert cer("khỏe", "khoé") > 0 and cer("khỏe", "khoe") > 0
    assert cer("quý của hoàng", "quý của hoàng") == 0.0 and cer("của", "cuả") > 0
