def get_can_chi_if_else(year):
    """
    Tính Can Chi của năm sử dụng if-else
    Can: 10 can (Giáp, Ất, Bính, Đinh, Mậu, Kỷ, Canh, Tân, Nhâm, Quý)
    Chi: 12 chi (Tý, Sửu, Dần, Mão, Thìn, Tỵ, Ngọ, Mùi, Thân, Dậu, Tuất, Hợi)
    """
    can = ["Canh", "Tân", "Nhâm", "Quý", "Giáp", "Ất", "Bính", "Đinh", "Mậu", "Kỷ"]

    chi = ["Thân", "Dậu", "Tuất", "Hợi", "Tý", "Sửu", "Dần", "Mão", "Thìn", "Tỵ", "Ngọ", "Mùi"]

    can_index = (year) % 10
    chi_index = (year) % 12

    return f"{can[can_index]} {chi[chi_index]}"

def get_zodiac_animal_if_else(year):
    """Tính con giáp theo năm sinh"""
    giap = ["Thân", "Dậu", "Tuất", "Hợi", "Tý", "Sửu", "Dần", "Mão", "Thìn", "Tỵ", "Ngọ", "Mùi"]
    mod = year % 12
    return giap[mod]

 # TEST CHƯƠNG TRÌNH
print("=== TÍNH LỊCH CAN CHI - PHIÊN BẢN IF-ELSE ===")
test_years = [2024, 2025, 1990, 2006, 2005]
for year in test_years:
    can_chi = get_can_chi_if_else(year)
    zodiac = get_zodiac_animal_if_else(year)
    print(f"Năm {year}: {can_chi} - Tuổi {zodiac}")
