"""The adjectives a passage uses for a country ("an American actor" says: country of citizenship, United States), by the title the KB gives the country.
The first one is what is written for the country when another one's adjective is replaced (gaps/misstated.py)."""

DEMONYMS = {k.strip(): [x.strip() for x in v.split(",")] for k, v in (line.split(":") for line in """
United States: American
United Kingdom: British, English, Scottish, Welsh, Northern Irish
United Kingdom of Great Britain and Ireland: British, English, Scottish, Welsh, Irish
Kingdom of Great Britain: British, English, Scottish, Welsh
Great Britain: British, English, Scottish, Welsh
Kingdom of England: English
England: English
Scotland: Scottish
Kingdom of Scotland: Scottish
Wales: Welsh
Northern Ireland: Northern Irish, Irish
Republic of Ireland: Irish
Ireland: Irish
Irish Free State: Irish
France: French
Kingdom of France: French
Second French Empire: French
Germany: German
German Empire: German
Weimar Republic: German
Nazi Germany: German
German Reich: German
East Germany: East German, German
West Germany: West German, German
German Confederation: German
Kingdom of Prussia: Prussian, German
Austria: Austrian
Austrian Empire: Austrian
Austria-Hungary: Austro-Hungarian, Austrian, Hungarian
Switzerland: Swiss
Liechtenstein: Liechtensteiner
Luxembourg: Luxembourgish, Luxembourgian
Belgium: Belgian
Southern Netherlands: Flemish
Netherlands: Dutch
Kingdom of the Netherlands: Dutch
Dutch Republic: Dutch
Denmark: Danish
Faroe Islands: Faroese
Norway: Norwegian
Sweden: Swedish
Finland: Finnish
Iceland: Icelandic
Italy: Italian
Kingdom of Italy: Italian
Republic of Venice: Venetian, Italian
San Marino: Sammarinese
Malta: Maltese
Spain: Spanish
Andorra: Andorran
Portugal: Portuguese
Kingdom of Portugal: Portuguese
Greece: Greek
Classical Athens: Athenian, Greek
Ancient Greece: Greek
Cyprus: Cypriot, Greek Cypriot, Turkish Cypriot
Byzantine Empire: Byzantine
Ancient Rome: Roman
Roman Empire: Roman
Turkey: Turkish
Ottoman Empire: Ottoman, Turkish
Russia: Russian
Russian Empire: Russian
Soviet Union: Soviet, Russian
Ukraine: Ukrainian
Belarus: Belarusian
Poland: Polish
Grand Duchy of Lithuania: Lithuanian
Lithuania: Lithuanian
Latvia: Latvian
Estonia: Estonian
Moldova: Moldovan
Romania: Romanian
Kingdom of Romania: Romanian
Bulgaria: Bulgarian
Hungary: Hungarian
Kingdom of Hungary: Hungarian
Czech Republic: Czech
Czechoslovakia: Czechoslovak, Czech, Slovak
Slovakia: Slovak
Slovenia: Slovenian, Slovene
Croatia: Croatian
Serbia: Serbian
Kingdom of Serbia: Serbian
Serbia and Montenegro: Serbian, Montenegrin
Montenegro: Montenegrin
Bosnia and Herzegovina: Bosnian, Bosnia and Herzegovina
North Macedonia: Macedonian
Albania: Albanian
Yugoslavia: Yugoslav, Yugoslavian
Kingdom of Yugoslavia: Yugoslav, Yugoslavian
Socialist Federal Republic of Yugoslavia: Yugoslav, Yugoslavian
Kosovo: Kosovan, Kosovar
Georgia (country): Georgian
Armenia: Armenian
Azerbaijan: Azerbaijani
Kazakhstan: Kazakhstani, Kazakh
Uzbekistan: Uzbekistani, Uzbek
Kyrgyzstan: Kyrgyzstani, Kyrgyz
Tajikistan: Tajikistani, Tajik
Turkmenistan: Turkmen
Mongolia: Mongolian
China: Chinese
Qing dynasty: Chinese
Ming dynasty: Chinese
Tang dynasty: Chinese
Hong Kong: Hong Kong
Taiwan: Taiwanese
Japan: Japanese
Empire of Japan: Japanese
Korea: Korean
South Korea: South Korean, Korean
North Korea: North Korean, Korean
India: Indian
British Raj: Indian
Pakistan: Pakistani
Bangladesh: Bangladeshi
Sri Lanka: Sri Lankan
Nepal: Nepalese, Nepali
Bhutan: Bhutanese
Maldives: Maldivian
Afghanistan: Afghan
Iran: Iranian, Persian
Iraq: Iraqi
Syria: Syrian
Lebanon: Lebanese
Jordan: Jordanian
Israel: Israeli
State of Palestine: Palestinian
Saudi Arabia: Saudi, Saudi Arabian
Yemen: Yemeni
Oman: Omani
United Arab Emirates: Emirati
Qatar: Qatari
Bahrain: Bahraini
Kuwait: Kuwaiti
Abbasid Caliphate: Abbasid
Thailand: Thai
Vietnam: Vietnamese
Cambodia: Cambodian
Laos: Laotian
Myanmar: Burmese
Malaysia: Malaysian
Singapore: Singaporean
Indonesia: Indonesian
Philippines: Filipino, Philippine
Australia: Australian
New Zealand: New Zealand
Fiji: Fijian
Papua New Guinea: Papua New Guinean
Samoa: Samoan
Tonga: Tongan
Hawaiian Kingdom: Hawaiian
Canada: Canadian
Mexico: Mexican
Cuba: Cuban
Puerto Rico: Puerto Rican
Jamaica: Jamaican
Haiti: Haitian
Dominican Republic: Dominican
Dominica: Dominican
Trinidad and Tobago: Trinidadian, Trinidad and Tobago
Barbados: Barbadian
The Bahamas: Bahamian
Guatemala: Guatemalan
Honduras: Honduran
El Salvador: Salvadoran
Nicaragua: Nicaraguan
Costa Rica: Costa Rican
Panama: Panamanian
Colombia: Colombian
Venezuela: Venezuelan
Ecuador: Ecuadorian
Peru: Peruvian
Bolivia: Bolivian
Chile: Chilean
Argentina: Argentine, Argentinian
Uruguay: Uruguayan
Paraguay: Paraguayan
Brazil: Brazilian
Suriname: Surinamese
Guyana: Guyanese
Egypt: Egyptian
Ancient Egypt: Egyptian
Libya: Libyan
Tunisia: Tunisian
Algeria: Algerian
Morocco: Moroccan
Sudan: Sudanese
Ethiopia: Ethiopian
Eritrea: Eritrean
Somalia: Somali, Somalian
Kenya: Kenyan
Uganda: Ugandan
Tanzania: Tanzanian
Rwanda: Rwandan
Burundi: Burundian
Democratic Republic of the Congo: Congolese
Republic of the Congo: Congolese
Gabon: Gabonese
Cameroon: Cameroonian
Nigeria: Nigerian
Benin: Beninese
Togo: Togolese
Ghana: Ghanaian
Ivory Coast: Ivorian
Liberia: Liberian
Sierra Leone: Sierra Leonean
Guinea: Guinean
The Gambia: Gambian
Senegal: Senegalese
Mali: Malian
Burkina Faso: Burkinabé, Burkinabe
Niger: Nigerien
Chad: Chadian
Cape Verde: Cape Verdean
Angola: Angolan
Zambia: Zambian
Zimbabwe: Zimbabwean
Malawi: Malawian
Mozambique: Mozambican
Namibia: Namibian
Botswana: Botswanan, Motswana
South Africa: South African
Madagascar: Malagasy
Mauritius: Mauritian
""".strip().splitlines())}
