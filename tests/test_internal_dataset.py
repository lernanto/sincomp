# -*- coding: utf-8 -*-

"""Tests for :mod:`sincomp._internal.dataset`.

The tests verify the base dataset types and the concrete dataset
loaders of the digitized sources (CCR, MCPDict, Beida zihui and
zhongguoyuyan) with mocked network access and mocked browser drivers.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import json
import os
import pandas
import selenium.webdriver
import unittest
import unittest.mock
import urllib

from sincomp._internal import dataset

from common import (
    gen_long, make_long, make_wide, mock_cache_dir, mock_dataset_dir,
    patch, unpatch
)


# raw response bodies of the zhongguoyuyan website returned by
# MockChrome, trimmed down to what the tests exercise: the survey
# information of two dialect spots, the records of both spots and the
# standard character list covering the characters of the records
_ZHONGGUOYUYAN_SURVEY = """\
{"dialectObj":[{"province":"山东","provinceCode":"06",\
"cityList":[{"_id":"06K06","province":"山东","city":"菏泽市",\
"source":"yubao","degree":"common","filepath":\
"山东/曹县需交文件电子版/模板表/其他/概况.xls","insertDate":"2020-06-19 20:11:\
33"},{"_id":"06K10","province":"山东","city":"枣庄市","source":\
"yubao","degree":"common","filepath":\
"山东/枣庄需交文件电子版/模板表/其他/概况.xls","insertDate":"2020-06-19 20:11:\
33"}]}]}"""

_ZHONGGUOYUYAN_STANDARD = """\
{"words":[{"cid":"0001","item":"多","memo":"","en_name":"many"},{"cid":"0002"\
,"item":"拖","memo":"","en_name":"drag"},{"cid":"0003","item":"大","memo":"～小"\
,"en_name":"big"},{"cid":"0004","item":"锣","memo":"","en_name":"gong"},{"cid\
":"0005","item":"左","memo":"","en_name":"left"},{"cid":"0006","item":"歌","me\
mo":"","en_name":"song"},{"cid":"0007","item":"个","memo":"","en_name":"one"}\
,{"cid":"0008","item":"可","memo":"","en_name":"can"},{"cid":"0009","item":"鹅\
","memo":"","en_name":"goose"},{"cid":"0010","item":"饿","memo":"","en_name":\
"hungry"},{"cid":"0011","item":"河","memo":"","en_name":"river"},{"cid":"0012\
","item":"茄","memo":"","en_name":"eggplant"},{"cid":"0013","item":"破","memo"\
:"","en_name":"break"},{"cid":"0014","item":"婆","memo":"","en_name":"mother-\
in-law"},{"cid":"0015","item":"磨","memo":"动","en_name":"grind"},{"cid":"0016\
","item":"磨","memo":"名","en_name":"mill"},{"cid":"0017","item":"躲","memo":""\
,"en_name":"hide"},{"cid":"0018","item":"螺","memo":"","en_name":"screw"},{"c\
id":"0019","item":"坐","memo":"","en_name":"sit"},{"cid":"0020","item":"锁","m\
emo":"","en_name":"lock"}]}"""

_ZHONGGUOYUYAN_POINTS = {
    "06K06": """\
{"code":200,"status":"success","description":"OK","data":\
{"mapLocation":{"point":{"longitude":115.50833333333334,\
"latitude":34.8},"location":{"insertDate":null,"uploader":\
null,"firstLevelid":"06K06","sheetName":null,"filepath":\
"山东/曹县需交文件电子版/模板表/其他/概况.xls","province":"山东","city":"菏泽市",\
"country":"曹县","village":"磐石街道办事处","street":"杜庄村",\
"oldProvince":null,"oldCity":null,"oldCountry":null,\
"oldVillage":null,"oldStreet":null,"eastlongitude":null,\
"northlatitude":null,"population":"170.8万（2017年）","nation":\
"少数民族有回、蒙古、藏、维吾尔、苗、彝、壮、布衣、朝鲜、满、侗、瑶、白、土家、哈尼、傣、佤、拉祜、景颇、仡佬、阿昌、塔基\
克、独龙、水、黎、土族等26个，共40380人。（2017年）","minorityInfo":"（无）",\
"dialectInfo":\
"本县汉语方言大致分为三类，第一类以旧县城为中心，包括城关以东一些乡镇，如：青堌集，大集、孙老家、候集、王集、南里集、倪集\
、邵庄、梁堤头、砖庙镇、古营集。第二类，主要包括桃源集、庄寨。第三类，包括青岗集、王庄寨、普连集、古营集。",\
"operaInfo":"有。当地常见地方戏为：豫剧、河南坠子、四平调、两夹弦。","source":"yubao",\
"degree":"common","area":"官话","slice":"中原官话","slices":\
"兖菏片"}},"resourceList":[{"sounder":"老男","count":20,"type":\
"单字","items":[{"audio":"山东/曹县需交文件电子版/录音/方言老男/单字/0001多.wav",\
"iid":"0001","oid":"06K06mb01dz","pronunPerson":"方言老男",\
"records":[{"finals":"uə","initial":"t","memo":"","tone":\
"213"}],"video":"6EE668005D41EDDA9C33DC5901307461","name":\
"多","en_name":"many","syllable":"tuə213 ","remark":"",\
"audioPlaying":false,"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0002拖.wav","iid":"0002","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"th","memo":"","tone":"213"}],"video":\
"DCFA463837D1454B9C33DC5901307461","name":"拖","en_name":\
"drag","syllable":"thuə213 ","remark":"","audioPlaying":\
false,"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0003大.wav","iid":"0003","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"a",\
"initial":"t","memo":"","tone":"312"}],"video":\
"E4E6CA623429C2549C33DC5901307461","name":"大","en_name":\
"big","syllable":"ta312 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0004锣.wav","iid":"0004","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"l","memo":"","tone":"53"}],"video":\
"DEA9BC3C106AB7879C33DC5901307461","name":"锣","en_name":\
"gong","syllable":"luə53 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0005左.wav","iid":"0005","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"ts","memo":"","tone":"44"}],"video":\
"FD2ACB7CE2049AF99C33DC5901307461","name":"左","en_name":\
"left","syllable":"tsuə44 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0006歌.wav","iid":"0006","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"k","memo":"","tone":"213"}],"video":\
"19728272B08293739C33DC5901307461","name":"歌","en_name":\
"song","syllable":"kə213 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0007个.wav","iid":"0007","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"k","memo":"","tone":"312"}],"video":\
"1E581F4A22A321549C33DC5901307461","name":"个","en_name":\
"one","syllable":"kə312 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0008可.wav","iid":"0008","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"kh","memo":"","tone":"44"}],"video":\
"1FCA89AD66F45C5E9C33DC5901307461","name":"可","en_name":\
"can","syllable":"khə44 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0009鹅.wav","iid":"0009","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"ɣ","memo":"","tone":"53"}],"video":\
"98C30BFD25D97DD69C33DC5901307461","name":"鹅","en_name":\
"goose","syllable":"ɣə53 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0010饿.wav","iid":"0010","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"ɣ","memo":"","tone":"312"}],"video":\
"8130B6839E9FDAFD9C33DC5901307461","name":"饿","en_name":\
"hungry","syllable":"ɣə312 ","remark":"","audioPlaying":\
false,"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0011河.wav","iid":"0011","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"x","memo":"","tone":"53"}],"video":\
"A1D3CA35425828BE9C33DC5901307461","name":"河","en_name":\
"river","syllable":"xə53 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0012茄.wav","iid":"0012","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"iə","initial":"tɕh","memo":"","tone":"53"}],"video":\
"430C87651C5EB5329C33DC5901307461","name":"茄","en_name":\
"eggplant","syllable":"tɕhiə53 ","remark":"","audioPlaying":\
false,"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0013破.wav","iid":"0013","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"ph","memo":"","tone":"312"}],"video":\
"E5FAFF7E9314A98C9C33DC5901307461","name":"破","en_name":\
"break","syllable":"phə312 ","remark":"","audioPlaying":\
false,"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0014婆.wav","iid":"0014","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"ph","memo":"","tone":"53"}],"video":\
"C8687A6785D34ABA9C33DC5901307461","name":"婆","en_name":\
"mother-in-law","syllable":"phə53 ","remark":"",\
"audioPlaying":false,"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0015磨.wav","iid":"0015","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"m","memo":"","tone":"53"}],"video":\
"D871B74DAEE61E549C33DC5901307461","name":"磨","en_name":\
"grind","syllable":"mə53 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0016磨.wav","iid":"0016","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"m","memo":"","tone":"312"}],"video":\
"A08B48253D3FD33A9C33DC5901307461","name":"磨","en_name":\
"mill","syllable":"mə312 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0017躲.wav","iid":"0017","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"t","memo":"","tone":"44"}],"video":\
"B2575DAE7E2665FB9C33DC5901307461","name":"躲","en_name":\
"hide","syllable":"tuə44 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0018螺.wav","iid":"0018","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"l","memo":"","tone":"53"}],"video":\
"A453261E871F02069C33DC5901307461","name":"螺","en_name":\
"screw","syllable":"luə53 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0019坐.wav","iid":"0019","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"ts","memo":"","tone":"312"}],"video":\
"A6089FD6B0075C649C33DC5901307461","name":"坐","en_name":\
"sit","syllable":"tsuə312 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/曹县需交文件电子版/录音/方言老男/单字/0020锁.wav","iid":"0020","oid":\
"06K06mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"s","memo":"","tone":"44"}],"video":\
"D2C63EC737DAA78F9C33DC5901307461","name":"锁","en_name":\
"lock","syllable":"suə44 ","remark":"","audioPlaying":false,\
"selected":false}]}]}}""",
    "06K10": """\
{"code":200,"status":"success","description":"OK","data":\
{"mapLocation":{"point":{"longitude":117.31430555555556,\
"latitude":34.78513888888889},"location":{"insertDate":null,\
"uploader":null,"firstLevelid":"06K10","sheetName":null,\
"filepath":"山东/枣庄需交文件电子版/模板表/其他/概况.xls","province":"山东",\
"city":"枣庄市","country":"薛城区","village":"临城街道","street":\
"北一社区","oldProvince":null,"oldCity":null,"oldCountry":null,\
"oldVillage":null,"oldStreet":null,"eastlongitude":null,\
"northlatitude":null,"population":"48.52万（截至2018年底）",\
"nation":\
"少数民族以回族为主，回族1535人，满族37人，蒙古族99人，彝族48人，苗族41人，壮族36人，黎族35人。",\
"minorityInfo":"（无）","dialectInfo":\
"枣庄市薛城区方言属于中原官话兖菏片。全境方言一致性较强。","operaInfo":\
"主要有柳琴戏，俗称拉魂腔，因常为盲人演唱，又叫瞎腔；还流行豫剧，过去曾有薛城豫剧团。另外，还有鲁南大鼓、说书等曲艺形式。\
","source":"yubao","degree":"common","area":"中原官话区","slice":\
"兖菏片","slices":"系属不明"}},"resourceList":[{"sounder":"老男",\
"count":20,"type":"单字","items":[{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0001多.wav","iid":"0001","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"t","memo":"","tone":"213"}],"video":\
"9D5BF29651F49DFA9C33DC5901307461","name":"多","en_name":\
"many","syllable":"tuə213 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0002拖.wav","iid":"0002","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"th","memo":"","tone":"213"}],"video":\
"F685E303F4D9EE979C33DC5901307461","name":"拖","en_name":\
"drag","syllable":"thuə213 ","remark":"","audioPlaying":\
false,"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0003大.wav","iid":"0003","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"a",\
"initial":"t","memo":"","tone":"41"}],"video":\
"7D683FF949DAD1EA9C33DC5901307461","name":"大","en_name":\
"big","syllable":"ta41 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0004锣.wav","iid":"0004","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"l","memo":"","tone":"55"}],"video":\
"F4DE3520F682A3299C33DC5901307461","name":"锣","en_name":\
"gong","syllable":"luə55 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0005左.wav","iid":"0005","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"ts","memo":"又","tone":"24"},{"finals":"ə",\
"initial":"pf","memo":"又","tone":"24"},{"finals":"yə",\
"initial":"tɕ","memo":"又","tone":"24"}],"video":\
"FA0CA25F76CAE7879C33DC5901307461","name":"左","en_name":\
"left","syllable":"tsuə24 pfə24 tɕyə24 ","remark":"又 又 又",\
"audioPlaying":false,"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0006歌.wav","iid":"0006","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"k","memo":"","tone":"213"}],"video":\
"01E3A44FED87BBF49C33DC5901307461","name":"歌","en_name":\
"song","syllable":"kə213 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0007个.wav","iid":"0007","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"k","memo":"","tone":"41"}],"video":\
"6549D7891822AE219C33DC5901307461","name":"个","en_name":\
"one","syllable":"kə41 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0008可.wav","iid":"0008","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"kh","memo":"","tone":"24"}],"video":\
"8CC39B83DC8BD6D89C33DC5901307461","name":"可","en_name":\
"can","syllable":"khə24 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0009鹅.wav","iid":"0009","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"ɣ","memo":"","tone":"55"}],"video":\
"6A6EB0E79C34D95F9C33DC5901307461","name":"鹅","en_name":\
"goose","syllable":"ɣə55 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0010饿.wav","iid":"0010","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"ɣ","memo":"","tone":"41"}],"video":\
"CCA9A09089B95A1B9C33DC5901307461","name":"饿","en_name":\
"hungry","syllable":"ɣə41 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0011河.wav","iid":"0011","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"x","memo":"","tone":"55"}],"video":\
"5D959CE565B386DB9C33DC5901307461","name":"河","en_name":\
"river","syllable":"xə55 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0012茄.wav","iid":"0012","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"iə","initial":"tɕh","memo":"","tone":"55"}],"video":\
"6E4F6FA3681DDA5C9C33DC5901307461","name":"茄","en_name":\
"eggplant","syllable":"tɕhiə55 ","remark":"","audioPlaying":\
false,"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0013破.wav","iid":"0013","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"ph","memo":"","tone":"41"}],"video":\
"4B0B50884B9EFE1D9C33DC5901307461","name":"破","en_name":\
"break","syllable":"phə41 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0014婆.wav","iid":"0014","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"ph","memo":"","tone":"55"}],"video":\
"E705015EF128B1379C33DC5901307461","name":"婆","en_name":\
"mother-in-law","syllable":"phə55 ","remark":"",\
"audioPlaying":false,"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0015磨.wav","iid":"0015","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"m","memo":"","tone":"55"}],"video":\
"1DEDD0F0604149859C33DC5901307461","name":"磨","en_name":\
"grind","syllable":"mə55 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0016磨.wav","iid":"0016","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":"ə",\
"initial":"m","memo":"","tone":"41"}],"video":\
"615D95445D5517099C33DC5901307461","name":"磨","en_name":\
"mill","syllable":"mə41 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0017躲.wav","iid":"0017","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"t","memo":"","tone":"24"}],"video":\
"032E55D7F2C54E3D9C33DC5901307461","name":"躲","en_name":\
"hide","syllable":"tuə24 ","remark":"","audioPlaying":false,\
"selected":false},{"audio":\
"山东/枣庄需交文件电子版/录音/方言老男/单字/0018螺.wav","iid":"0018","oid":\
"06K10mb01dz","pronunPerson":"方言老男","records":[{"finals":\
"uə","initial":"l","memo":"","tone":"55"}],"video":\
"C82CCDD96A4382499C33DC5901307461","name":"螺","en_name":\
"screw","syllable":"luə55 ","remark":"","audioPlaying":false,\
"selected":false}]}]}}""",
}


class MockChrome(unittest.mock.MagicMock):
    """Fake selenium Chrome driver serving the hardcoded response bodies."""

    def get(self, url):
        self.components = urllib.parse.urlparse(url)

    def get_log(self, log_type):
        if self.components.path == "/index":
            url = self.components \
                ._replace(path="/api/mongo/query/latestSurveyMongo").geturl()
        elif self.components.path.startswith("/point/"):
            url = self.components \
                ._replace(path="/api/mongo/resource/normal").geturl()
        else:
            url = self.components.geturl()

        message = {
            "method": "Network.responseReceived",
            "params": {
                "requestId": "1.1",
                "response": {
                    "url": url
                }
            }
        }
        return [{"message": json.dumps({"message": message})}]

    def execute_cdp_cmd(self, cmd, cmd_args):
        if self.components.path == "/index":
            body = _ZHONGGUOYUYAN_SURVEY
        elif self.components.path == "/api/api/media/standard":
            body = _ZHONGGUOYUYAN_STANDARD
        else:
            body = _ZHONGGUOYUYAN_POINTS[self.components.path.split("/")[-1]]

        return {"body": body}


class PatchedTestCase(unittest.TestCase):
    """Base class applying the test mocks at the test level.

    The mocks live in the virtual file system and the fake network
    access started by patch, and the fake Chrome driver replaces the
    selenium driver. No module is reloaded: the internal dataset
    module holds no import-time evaluation of the patched environment.
    """

    def setUp(self):
        super().setUp()

        self.patchers = patch()
        self.chrome_patcher = unittest.mock.patch.object(
            selenium.webdriver,
            "Chrome",
            MockChrome
        )
        self.chrome_patcher.start()
        self.addCleanup(self.stop_mocks)

    def stop_mocks(self):
        self.chrome_patcher.stop()
        unpatch(self.patchers)


class TestDataset(PatchedTestCase):
    def setUp(self):
        super().setUp()

        self.dataset = dataset.Dataset(make_long())

    def test_intern_columns(self):
        # equal strings of the view columns share one object across
        # the dialects
        data = make_long()[["did", "cid", "character", "pronunciation"]]
        ds = dataset.Dataset(data)
        first = ds.get_data("08533")
        second = ds.get_data("23C57")

        def shared(column, value):
            self.assertIs(
                first.loc[first[column] == value, column].iloc[0],
                second.loc[second[column] == value, column].iloc[0],
            )

        # the raw columns share their strings through their caches
        shared("character", "火")
        shared("cid", "0024")
        # the segment columns are split from the pronunciation column
        # and share their strings through the feature cache
        shared("initial", "ph")
        shared("tone", "5")
        # the final column is joined from the interned segments
        shared("final", "i")

    def test_to_wide_matches_make_wide(self):
        # the wide table of all dialects equals the one pivoted from
        # the long-form samples by make_wide
        expected = make_wide()
        wide = self.dataset.to_wide(
            index="cid",
            values=[
                "initial", "medial", "nucleus", "coda", "tone", "final",
                "pronunciation",
            ],
            fill_value="",
        )

        self.assertListEqual(wide.index.tolist(), expected.index.tolist())
        self.assertListEqual(
            wide.columns.tolist(), expected.columns.tolist()
        )
        self.assertTrue((wide.to_numpy() == expected.to_numpy()).all())

    def test_to_wide_default_values(self):
        # the default pivots every view column except did and cid
        wide = self.dataset.to_wide(index="cid", fill_value="")

        self.assertEqual(
            list(wide["08533"].columns),
            [
                "character", "initial", "medial", "nucleus", "coda",
                "tone", "final", "pronunciation",
            ],
        )
        self.assertEqual(wide.loc["0024", ("08533", "character")], "火")

    def test_to_wide_joins_duplicate_values(self):
        # the character 把 (0028) has two samples in 23C57, the wide
        # table joins their values with a space
        wide = self.dataset.to_wide(index="cid", fill_value="")

        self.assertEqual(wide.loc["0028", ("23C57", "initial")], "ɓ ɓ")
        self.assertEqual(wide.loc["0028", ("23C57", "medial")], "∅ u")
        self.assertEqual(wide.loc["0028", ("23C57", "tone")], "31 31")
        # the single sample of 08533 keeps its own value
        self.assertEqual(wide.loc["0028", ("08533", "initial")], "p")

    def test_to_wide_joins_missing_values(self):
        # a duplicate group holding no value joins to a missing value
        # rather than an empty string: the two samples of 重 (0981) in
        # 23C57 lose their tone values
        data = make_long()[["did", "cid", "initial", "tone"]]
        data.loc[data.index[-2:], "tone"] = None
        wide = dataset.Dataset(data).to_wide(index="cid")

        self.assertTrue(pandas.isna(wide.loc["0981", ("23C57", "tone")]))
        # the values of the other columns still join
        self.assertEqual(wide.loc["0981", ("23C57", "initial")], "ɗ ɗ")

    def test_to_wide_custom_aggfunc(self):
        # duplicate cells are collapsed by the given aggregation
        # function, e.g. 把 (0028) keeps the values of its first
        # sample in 23C57
        wide = self.dataset.to_wide(index="cid", aggfunc="first")

        self.assertEqual(wide.loc["0028", ("23C57", "initial")], "ɓ")
        self.assertEqual(wide.loc["0028", ("23C57", "medial")], "∅")
        self.assertEqual(wide.loc["0028", ("23C57", "tone")], "31")

    def test_to_wide_transposed_layout(self):
        # index="did" swaps the roles of the dialects and the characters
        wide = self.dataset.to_wide(index="did", fill_value="")

        self.assertEqual(wide.loc["08533", ("0024", "initial")], "x")
        self.assertEqual(wide.loc["23C57", ("0028", "initial")], "ɓ ɓ")
        self.assertEqual(wide.loc["23C57", ("0028", "tone")], "31 31")
        # 数 (0107) is not recorded by 08533
        self.assertEqual(wide.loc["08533", ("0107", "initial")], "")

    def test_to_wide_fill_value(self):
        # combinations absent from the data hold the fill value, e.g.
        # 数 (0107) is only recorded by 23C57
        # the default fill value is the missing value
        wide = self.dataset.to_wide(index="cid", values=["initial"])
        self.assertTrue(pandas.isna(wide.loc["0107", "08533"]))

        wide = self.dataset.to_wide(
            index="cid", values=["initial"], fill_value=""
        )
        self.assertEqual(wide.loc["0107", "08533"], "")

    def test_to_wide_sorts_rows_and_columns(self):
        dids = self.dataset.dialect_ids

        # the rows and the column groups are sorted by default
        wide = self.dataset.to_wide(index="cid")
        self.assertEqual(list(wide.index), sorted(wide.index))
        self.assertEqual(list(wide.columns.levels[0]), sorted(dids))

        # with sort=False both keep the order of appearance
        wide = self.dataset.to_wide(index="cid", sort=False)
        self.assertEqual(
            list(wide.index),
            self.dataset.data["cid"].drop_duplicates().tolist(),
        )
        self.assertEqual(list(wide.columns.levels[0]), dids)

    def test_to_wide_single_value_keeps_flat_columns(self):
        # a single value column yields a flat column index holding the
        # dialects instead of a MultiIndex
        wide = self.dataset.to_wide(index="cid", values="tone", sort=False)

        self.assertNotIsInstance(wide.columns, pandas.MultiIndex)
        self.assertEqual(wide.columns.name, "did")
        self.assertListEqual(wide.columns.tolist(), ["08533", "23C57"])
        self.assertEqual(wide.loc["0024", "08533"], "533")
        self.assertEqual(wide.loc["0028", "23C57"], "31 31")

    def test_to_wide_rejects_unknown_index(self):
        with self.assertRaises(KeyError):
            self.dataset.to_wide(index="character")

    def test_to_wide_drops_missing_keys(self):
        # samples without a cid are dropped when the raw data is
        # loaded, so they hold no cell
        data = make_long()[["did", "cid", "initial"]]
        data.loc[data.index[0], "cid"] = None
        wide = dataset.Dataset(data).to_wide(
            index="did", values=["initial"], sort=False
        )

        self.assertListEqual(
            wide.columns.tolist(),
            data["cid"].dropna().drop_duplicates().tolist(),
        )
        # the dropped sample of 08533 leaves its cell missing while
        # the sample of 23C57 fills the column
        self.assertTrue(pandas.isna(wide.loc["08533", "0024"]))
        self.assertEqual(wide.loc["23C57", "0024"], "ɦ")

    def test_to_wide_empty_dataset(self):
        wide = dataset.Dataset().to_wide()

        self.assertEqual(wide.shape, (0, 0))
        self.assertEqual(wide.index.name, "did")
        self.assertEqual(list(wide.columns.names), ["cid", None])

    def test_get_data(self):
        # basic fields are in canonical order before dataset-specific
        # columns
        data = self.dataset.get_data("08533")
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 20)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )

    def test_dialect_ids(self):
        self.assertListEqual(self.dataset.dialect_ids, ["08533", "23C57"])

    def test_dialects(self):
        dialects = self.dataset.dialects
        self.assertIsInstance(dialects, pandas.DataFrame)
        self.assertListEqual(dialects.index.tolist(), ["08533", "23C57"])

    def test_characters(self):
        chars = self.dataset.characters
        self.assertIsInstance(chars, pandas.DataFrame)
        self.assertGreater(chars.shape[0], 0)
        self.assertIn("character", chars.columns)
        self.assertEqual(chars.index.name, "cid")

    def test_data(self):
        data = self.dataset.data
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 47)
        # basic fields are in canonical order before dataset-specific
        # columns
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )

    def test_items(self):
        count = 0
        for did, data in self.dataset.items():
            self.assertIsInstance(data, pandas.DataFrame)
            self.assertListEqual(
                data.columns.tolist(),
                [
                    "did",
                    "cid",
                    "character",
                    "initial",
                    "medial",
                    "nucleus",
                    "coda",
                    "tone",
                    "final",
                    "pronunciation"
                ]
            )
            self.assertTrue((data["did"] == did).all())

            count += 1

        self.assertEqual(count, 2)

    def test_iterrows(self):
        count = 0
        for i, r in self.dataset.iterrows():
            self.assertIsInstance(r, pandas.Series)
            self.assertListEqual(
                r.index.tolist(),
                [
                    "did",
                    "cid",
                    "character",
                    "initial",
                    "medial",
                    "nucleus",
                    "coda",
                    "tone",
                    "final",
                    "pronunciation",
                ]
            )

            count += 1

        self.assertEqual(count, self.dataset.data.shape[0])

    def test_select(self):
        other = self.dataset.select(["08533"])
        self.assertIsInstance(other, dataset.LinkDataset)
        self.assertListEqual(other.dialect_ids, ["08533"])

        data = other.data
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 20)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )

    def test_sample(self):
        other = self.dataset.sample(n=1)
        self.assertIsInstance(other, dataset.LinkDataset)
        self.assertEqual(len(other), 1)
        self.assertIn(other.dialect_ids[0], self.dataset.dialect_ids)

        data = other.data
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )

    def test_shuffle(self):
        other = self.dataset.shuffle()
        self.assertIsInstance(other, dataset.LinkDataset)
        self.assertSetEqual(set(self.dataset.dialect_ids), set(other.dialect_ids))

        data1 = self.dataset.data
        data2 = other.select().data
        self.assertIsInstance(data2, pandas.DataFrame)
        self.assertEqual(data1.shape[0], data2.shape[0])
        self.assertListEqual(data1.columns.tolist(), data2.columns.tolist())

    def test_len(self):
        self.assertEqual(len(self.dataset), 2)

    def test_iter(self):
        count = 0
        for data in iter(self.dataset):
            self.assertIsInstance(data, pandas.DataFrame)
            self.assertListEqual(
                data.columns.tolist(),
                [
                    "did",
                    "cid",
                    "character",
                    "initial",
                    "medial",
                    "nucleus",
                    "coda",
                    "tone",
                    "final",
                    "pronunciation"
                ]
            )

            count += 1

        self.assertEqual(count, 2)

    def test_getitem(self):
        # accessing a column by name returns the column as a Series,
        # including the real feature value columns
        column = self.dataset["initial"]
        self.assertIsInstance(column, pandas.Series)
        self.assertEqual(column.shape[0], self.dataset.data.shape[0])

    def test_getitem_view(self):
        # accessing a view column by name returns the column as a
        # Series; the raw data holds both the recorded final and
        # pronunciation columns besides the segment columns, so the
        # recorded values are returned as is
        data = self.dataset.data
        row = data[data["cid"] == "0538"].index[0]
        self.assertEqual(self.dataset["final"][row], "iɛ̃")
        self.assertEqual(self.dataset["pronunciation"][row], "iɛ̃45")

    def test_split_empty_segments_use_placeholder(self):
        source = make_long()
        row = source.loc[
            (source["did"] == "08533") & (source["cid"] == "0024"),
            ["did", "cid", "character", "final"],
        ].iloc[[0]]
        data = dataset.Dataset(row)

        self.assertEqual(data["medial"].iloc[0], "∅")
        self.assertEqual(data["nucleus"].iloc[0], "u")
        self.assertEqual(data["coda"].iloc[0], "∅")

        row = source.loc[
            (source["did"] == "08533") & (source["cid"] == "0046"),
            ["did", "cid", "character", "pronunciation"],
        ].iloc[[0]]
        data = dataset.Dataset(row, empty_value="ZERO")

        self.assertEqual(data["coda"].iloc[0], "ZERO")

    def test_missing_and_placeholder_finals_split_independently(self):
        source = make_long()
        table = source.loc[
            (source["did"] == "08533")
            & source["cid"].isin(["0024", "0046"]),
            ["did", "cid", "character", "final"],
        ].copy()
        table.loc[table["cid"] == "0024", "final"] = pandas.NA
        table.loc[table["cid"] == "0046", "final"] = "∅"
        data = dataset.Dataset(table)

        segments = data[["cid", "medial", "nucleus", "coda"]]
        missing = segments.loc[
            segments["cid"] == "0024", ["medial", "nucleus", "coda"]
        ]
        placeholder = segments.loc[
            segments["cid"] == "0046", ["medial", "nucleus", "coda"]
        ]

        self.assertTrue(missing.isna().all().all())
        self.assertListEqual(
            placeholder.iloc[0].tolist(),
            ["∅", "∅", "∅"],
        )

    def test_empty_value_none_leaves_empty_segments_unmarked(self):
        source = make_long()
        row = source.loc[
            (source["did"] == "08533") & (source["cid"] == "0024"),
            ["did", "cid", "character", "final"],
        ].iloc[[0]]
        data = dataset.Dataset(row, empty_value=None)

        self.assertEqual(data["medial"].iloc[0], "")
        self.assertEqual(data["nucleus"].iloc[0], "u")
        self.assertEqual(data["coda"].iloc[0], "")

    def test_join_segments_omits_placeholder(self):
        source = make_long()
        row = source.loc[
            (source["did"] == "08533") & (source["cid"] == "0024"),
            [
                "did", "cid", "character", "initial", "medial",
                "nucleus", "coda", "tone",
            ],
        ].iloc[[0]]
        data = dataset.Dataset(row, empty_value="∅")

        self.assertEqual(data["final"].iloc[0], "u")
        self.assertEqual(data["pronunciation"].iloc[0], "xu533")

    def test_getitem_view_cached(self):
        # a view column missing from the raw data is joined at most once
        # per dialect, the joined columns are cached per dialect on the
        # dataset instance and reused by later accesses
        self.dataset["pronunciation"]

        for did in self.dataset.dialect_ids:
            self.assertIn("pronunciation", self.dataset._view[did].columns)
            self.assertTrue(
                self.dataset._get_view(did, "pronunciation").equals(
                    self.dataset._view[did]["pronunciation"]
                )
            )

    def test_view_cache_per_instance(self):
        # the joined view columns are cached on the dataset instance
        # rather than shared across instances
        self.dataset["pronunciation"]

        other = dataset.Dataset(make_long())
        self.assertEqual(other._view, {})

    def test_data_keeps_recorded_final(self):
        # a table holding a final column besides the segment columns
        # keeps its own final column as is, and the pronunciation
        # column joins the recorded final column rather than the
        # segments split from it
        table = make_long().drop(columns=["pronunciation"])
        data = dataset.Dataset(table)

        output = data.data
        row = output[output["cid"] == "0517"].index[0]
        self.assertEqual(output.loc[row, "final"], "iɛʔ")
        self.assertEqual(output.loc[row, "pronunciation"], "tɕhiɛʔ5")

    def test_getitem_list(self):
        # accessing several columns returns them as a DataFrame, mixing
        # real and view columns
        columns = self.dataset[["initial", "final", "tone"]]
        self.assertIsInstance(columns, pandas.DataFrame)
        self.assertListEqual(
            columns.columns.tolist(),
            ["initial", "final", "tone"]
        )
        self.assertEqual(columns.shape[0], self.dataset.data.shape[0])

    def test_getitem_unknown(self):
        # unknown column names raise KeyError like a DataFrame
        with self.assertRaises(KeyError):
            self.dataset["unknown"]

        with self.assertRaises(KeyError):
            self.dataset[["initial", "unknown"]]

        # an empty dataset holds no data to derive the columns from,
        # feature value and view columns return empty results while
        # unknown names still raise KeyError
        empty = dataset.Dataset(pandas.DataFrame(columns=["did", "cid"]))
        self.assertEqual(len(empty["final"]), 0)
        with self.assertRaises(KeyError):
            empty["unknown"]
        self.assertListEqual(
            empty[["final", "pronunciation"]].columns.tolist(),
            ["final", "pronunciation"]
        )

        partial = dataset.Dataset(make_long()[["did", "cid"]])
        self.assertTrue(partial["final"].isna().all())

    def test_identity_views(self):
        source = make_long()
        dids = source["did"].drop_duplicates().tolist()
        known = source[source["did"] == dids[0]].iloc[[0]]
        matching = source[
            (source["did"] == dids[1])
            & (source["cid"] == known.iloc[0]["cid"])
        ].iloc[[0]]
        unmapped = source[
            (source["did"] == dids[1])
            & (source["cid"] != known.iloc[0]["cid"])
        ].iloc[[0]]
        table = pandas.concat([known, matching, unmapped], ignore_index=True)
        table.loc[[1, 2], "character"] = pandas.NA
        data = dataset.Dataset(table)

        dialect_data = data.get_data(dids[1])
        self.assertTrue(pandas.isna(dialect_data.iloc[0]["character"]))
        self.assertTrue(pandas.isna(dialect_data.iloc[1]["character"]))

        class DatasetWithMissingCharacterColumn(dataset.Dataset):
            @property
            def dialect_ids(self):
                return dids

            def _get_raw_data(self, did):
                rows = table[table["did"] == did].drop(columns="did")
                if did == dids[1]:
                    rows = rows.drop(columns="character")
                return rows

        missing_character_column = DatasetWithMissingCharacterColumn()
        dialect_data = missing_character_column.get_data(dids[1])
        self.assertEqual(
            dialect_data.iloc[0]["character"], known.iloc[0]["character"]
        )
        self.assertTrue(pandas.isna(dialect_data.iloc[1]["character"]))

        class DatasetWithMixedIdentityColumns(dataset.Dataset):
            @property
            def dialect_ids(self):
                return dids

            def _get_raw_data(self, did):
                rows = source[source["did"] == did].iloc[[0]]
                if did == dids[0]:
                    return rows[["cid", "character"]]
                return rows[["character"]]

        mixed = DatasetWithMixedIdentityColumns()
        character_id = source[source["did"] == dids[0]].iloc[0]["cid"]
        character = source[source["did"] == dids[1]].iloc[0]["character"]
        self.assertIn(character_id, mixed.characters.index)
        self.assertIn(character, mixed.characters.index)
        self.assertEqual(mixed.get_data(dids[1])["cid"].iloc[0], character)

        character_only_data = source.iloc[[0]][["did", "character"]]
        character_only = dataset.Dataset(character_only_data)
        self.assertEqual(
            character_only["cid"].tolist(),
            character_only_data["character"].tolist(),
        )

    def test_raw_data_drops_records_without_required_identity(self):
        source = make_long()
        missing_fields = dataset.Dataset(source.iloc[[0]][["did", "initial"]])
        with self.assertRaisesRegex(KeyError, "cid"):
            missing_fields.get_data(source.iloc[0]["did"])

        source_with_characters = make_long()
        missing_values_data = source_with_characters.iloc[:2][
            ["did", "cid", "character"]
        ].copy()
        missing_values_data.loc[
            missing_values_data.index[1], "cid"
        ] = pandas.NA
        missing_values = dataset.Dataset(missing_values_data)
        raw = missing_values._get_raw_data(missing_values_data.iloc[0]["did"])
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw["cid"].iloc[0], source_with_characters.iloc[0]["cid"])
        self.assertFalse(raw["cid"].isna().any())
        self.assertTrue(missing_values._data["cid"].isna().any())

        character_only_data = source_with_characters.iloc[:2][
            ["did", "character"]
        ].copy()
        character_only_data.loc[
            character_only_data.index[1], "character"
        ] = pandas.NA
        character_only = dataset.Dataset(character_only_data)
        self.assertNotIn("cid", character_only._data.columns)
        did = character_only_data.iloc[0]["did"]
        raw = character_only._get_raw_data(did)
        self.assertEqual(len(raw), 1)
        self.assertFalse(raw["character"].isna().any())
        self.assertEqual(
            character_only["cid"].tolist(),
            [source_with_characters.iloc[0]["character"]],
        )
        self.assertListEqual(
            character_only.characters.index.tolist(),
            [source_with_characters.iloc[0]["character"]],
        )
        self.assertEqual(character_only.characters.index.name, "cid")

    def test_raw_data_fills_missing_dialect_id_in_view(self):
        class DatasetWithoutDid(dataset.Dataset):
            @property
            def dialect_ids(self):
                return [make_long().iloc[0]["did"]]

            def _get_raw_data(self, did):
                return make_long().iloc[[0]].drop(columns="did")

        data = DatasetWithoutDid().data
        self.assertEqual(data["did"].tolist(), [make_long().iloc[0]["did"]])

    def test_view_columns(self):
        # the view final column joins the medial, nucleus and coda
        # columns, and the view pronunciation column joins the initial,
        # medial, nucleus, coda and tone columns; missing values
        # propagate to the result
        table = make_long()[["did", "cid", "initial", "final", "tone"]]
        table.loc[table["cid"] == "0819", "tone"] = None
        data = dataset.Dataset(table)

        output = data.data
        row = output[output["cid"] == "0024"].index[0]
        self.assertListEqual(
            output.loc[row, ["final", "pronunciation"]].tolist(),
            ["u", "xu533"]
        )
        row = output[output["cid"] == "0538"].index[0]
        self.assertListEqual(
            output.loc[row, ["final", "pronunciation"]].tolist(),
            ["iɛ̃", "iɛ̃45"]
        )
        # the final is complete even when the tone is missing, while the
        # pronunciation is missing
        row = output[output["cid"] == "0819"].index[0]
        self.assertEqual(output.loc[row, "final"], "iʔ")
        self.assertTrue(pandas.isna(output.loc[row, "pronunciation"]))

    def test_both_view_columns(self):
        # a table holding both a final and a pronunciation column gets
        # the feature value columns covered by either of them derived
        # on demand: the segments split from the final column take
        # precedence over those split from the pronunciation column
        table = make_long()[["did", "cid", "final", "pronunciation"]]
        data = dataset.Dataset(table)

        output = data.data
        self.assertListEqual(
            output.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ],
        )
        self.assertTrue(pandas.isna(output.loc[0, "character"]))
        self.assertListEqual(
            output.iloc[0, [0, 1, 3, 4, 5, 6, 7, 8, 9]].tolist(),
            ["08533", "0024", "x", "∅", "u", "∅", "533", "u", "xu533"],
        )

    def test_pronunciation_column(self):
        # data tables may provide whole syllables in a pronunciation
        # column; they are derived into the initial, segments and tone
        # columns on the first access, and the view final and
        # pronunciation columns restore the original values
        data = dataset.Dataset(
            make_long()[["did", "cid", "pronunciation"]]
        )

        output = data.data
        self.assertListEqual(
            output.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )
        row = output[output["cid"] == "0024"].index[0]
        self.assertListEqual(
            output.loc[row, ["initial", "nucleus", "tone"]].tolist(),
            ["x", "u", "533"]
        )
        # the zero initial is an empty value and joins as an empty string
        row = output[output["cid"] == "0538"].index[0]
        self.assertListEqual(
            output.loc[row, ["medial", "nucleus", "tone"]].tolist(),
            ["i", "ɛ̃", "45"]
        )

        # the tone may be annotated with tone value characters
        special = dataset.Dataset(pandas.DataFrame([
            ("d", "1", "xu⁵⁵"),
            ("d", "2", "ʰ533"),
            ("d", "3", None),
        ], columns=["did", "cid", "pronunciation"]))

        output = special.data

        self.assertListEqual(
            output.loc[0, ["initial", "nucleus", "tone"]].tolist(),
            ["x", "u", "⁵⁵"]
        )
        # syllables that cannot be parsed into any valid feature value,
        # including missing syllables, contribute missing values
        self.assertListEqual(output["cid"].tolist(), ["1", "2", "3"])

    def test_add(self):
        other = dataset.Dataset(list(gen_long())[1])
        output = self.dataset + other

        self.assertIsInstance(output, dataset.LinkDataset)
        self.assertEqual(len(output), len(self.dataset) + len(other))

        data = output.data
        self.assertEqual(
            data.shape[0],
            self.dataset.data.shape[0] + other.data.shape[0]
        )
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )


class TestLinkDataset(PatchedTestCase):
    def setUp(self):
        super().setUp()

        self.dataset = dataset.Dataset(make_long()) \
            + dataset.Dataset(list(gen_long())[1])

    def test_get_data(self):
        # basic fields are in canonical order before dataset-specific
        # columns
        data = self.dataset.get_data("08533")
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 20)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )

    def test_dialect_ids(self):
        self.assertListEqual(
            self.dataset.dialect_ids,
            ["08533", "23C57", "28E71", "35H18"]
        )

    def test_dialects(self):
        dialects = self.dataset.dialects
        self.assertIsInstance(dialects, pandas.DataFrame)
        self.assertListEqual(
            dialects.index.tolist(),
            ["08533", "23C57", "28E71", "35H18"]
        )

    def test_characters(self):
        chars = self.dataset.characters
        self.assertIsInstance(chars, pandas.DataFrame)
        self.assertGreater(chars.shape[0], 0)
        self.assertIn("character", chars.columns)

    def test_select(self):
        other = self.dataset.select(["08533", "28E71"])
        self.assertIsInstance(other, dataset.LinkDataset)
        self.assertListEqual(other.dialect_ids, ["08533", "28E71"])

        data = other.data
        self.assertEqual(
            data.shape[0],
            self.dataset.get_data("08533").shape[0]
            + self.dataset.get_data("28E71").shape[0]
        )
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )

    def test_data(self):
        data = self.dataset.data
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 89)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )

    def test_iterrows(self):
        count = 0
        for i, r in self.dataset.iterrows():
            self.assertIsInstance(r, pandas.Series)
            self.assertListEqual(
                r.index.tolist(),
                [
                    "did",
                    "cid",
                    "character",
                    "initial",
                    "medial",
                    "nucleus",
                    "coda",
                    "tone",
                    "final",
                    "pronunciation"
                ]
            )

            count += 1

        self.assertEqual(count, self.dataset.data.shape[0])


class TestFileDataset(PatchedTestCase):
    def setUp(self):
        super().setUp()

        # the mock dataset directory lives in the virtual file system
        # mounted by the module patches
        self.dataset = dataset.FileDataset(
            data_dir=os.path.join(mock_dataset_dir, "custom_dataset1")
        )

    def test_get_data(self):
        data = self.dataset.get_data("08533")
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 20)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )

    def test_intern_raw_columns(self):
        # equal strings of the raw columns share one object across
        # the dialects
        first = self.dataset.get_data("08533")
        second = self.dataset.get_data("23C57")
        self.assertIs(
            first["character"].iloc[0], second["character"].iloc[0]
        )
        self.assertIs(first["cid"].iloc[0], second["cid"].iloc[0])
        self.assertIs(
            first.loc[first["initial"] == "ph", "initial"].iloc[0],
            second.loc[second["initial"] == "ph", "initial"].iloc[0],
        )

    def test_raw_data_drops_records_without_identity_or_features(self):
        for identity in ("cid", "character"):
            with self.subTest(identity=identity):
                did = make_long().iloc[0]["did"]
                source = dataset.FileDataset(
                    dialect_ids=[did],
                    files=[f"{did}.csv"],
                )
                raw = make_long().iloc[:4][
                    ["cid", "character", "initial", "final", "tone"]
                ].copy()
                if identity == "character":
                    raw = raw.drop(columns="cid")
                features = ["initial", "final", "tone"]
                valid_identity = raw.iloc[0][identity]
                raw.loc[1, identity] = pandas.NA
                raw.loc[2, features] = pandas.NA
                with (
                    unittest.mock.patch.object(
                        dataset.pandas, "read_csv", return_value=raw
                    ),
                    unittest.mock.patch.object(
                        dataset.logger, "warning"
                    ) as warning,
                ):
                    data = source._get_raw_data(did)

                self.assertEqual(len(data), 2)
                self.assertListEqual(
                    data[identity].tolist(),
                    [valid_identity, raw.iloc[3][identity]],
                )
                warning.assert_called_once()
                self.assertIn(
                    "dropped 2 record(s)", warning.call_args.args[0]
                )

    def test_raw_data_without_feature_columns_raises_value_error(self):
        did = make_long().iloc[0]["did"]
        source = dataset.FileDataset(
            dialect_ids=[did],
            files=[f"{did}.csv"],
        )
        raw = make_long().iloc[[0]][["cid"]]
        with unittest.mock.patch.object(
            dataset.pandas, "read_csv", return_value=raw
        ):
            with self.assertRaises(ValueError):
                source._get_raw_data(did)

    def test_dialect_ids(self):
        self.assertListEqual(self.dataset.dialect_ids, ["08533", "23C57"])

    def test_dialects(self):
        dialects = self.dataset.dialects
        self.assertIsInstance(dialects, pandas.DataFrame)
        self.assertListEqual(dialects.index.tolist(), ["08533", "23C57"])

    def test_characters(self):
        chars = self.dataset.characters
        self.assertIsInstance(chars, pandas.DataFrame)
        self.assertGreater(chars.shape[0], 0)
        self.assertIn("character", chars.columns)
        self.assertEqual(chars.index.name, "cid")

    def test_character_file_without_cid_uses_character_as_id(self):
        source = dataset.FileDataset(
            dialect_ids=[],
            files=[],
            character_file=os.path.join(mock_dataset_dir, "characters.csv"),
        )
        with unittest.mock.patch.object(
            dataset.pandas,
            "read_csv",
            return_value=make_long().iloc[[0]][
                ["character"]
            ],
        ):
            characters = source.characters

        self.assertEqual(characters.index.name, "cid")
        self.assertListEqual(
            characters.index.tolist(),
            [make_long().iloc[0]["character"]],
        )

    def test_data(self):
        data = self.dataset.data
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 47)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )


class TestCCRDataset(PatchedTestCase):
    def setUp(self):
        # use a test dialect information file instead of the official one
        super().setUp()

        self.dataset = dataset.CCRDataset(
            os.path.join(mock_cache_dir, "ccr"),
            dialect_file=os.path.join(mock_dataset_dir, "ccr_dialects.csv")
        )

    def test_get_data(self):
        data = self.dataset.get_data("027")
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 20)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation",
                "tone_category",
                "note"
            ]
        )

    def test_dialect_ids(self):
        self.assertListEqual(self.dataset.dialect_ids, ["027", "072"])

    def test_dialects(self):
        dialects = self.dataset.dialects
        self.assertIsInstance(dialects, pandas.DataFrame)
        self.assertListEqual(dialects.index.tolist(), ["027", "072"])
        self.assertListEqual(
            dialects.columns.tolist(),
            [
                "name",
                "province",
                "city",
                "county",
                "town",
                "village",
                "group",
                "subgroup",
                "cluster",
                "subcluster",
                "spot",
                "latitude",
                "longitude"
            ]
        )

    def test_characters(self):
        chars = self.dataset.characters
        self.assertIsInstance(chars, pandas.DataFrame)
        self.assertGreater(chars.shape[0], 0)
        self.assertIn("character", chars.columns)

    def test_data(self):
        data = self.dataset.data
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 40)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation",
                "tone_category",
                "note"
            ]
        )

    def test_data_keeps_string_values(self):
        # the cells of the in-memory xlsx fixtures are written as
        # strings; the loader must keep them as strings instead of
        # letting pandas infer numeric columns, which would turn
        # values like "1" or "55" into numbers
        data = self.dataset.data
        for column in ("did", "cid", "character", "tone"):
            self.assertTrue(pandas.api.types.is_string_dtype(data[column]))
            self.assertTrue(
                data[column].map(lambda value: isinstance(value, str)).all()
            )


class TestMCPDictDataset(PatchedTestCase):
    def setUp(self):
        super().setUp()

        self.dataset = dataset.MCPDictDataset(
            os.path.join(mock_cache_dir, "mcpdict")
        )

    def test_tone_map(self):
        tone_map = self.dataset.tone_map
        self.assertIsInstance(tone_map, pandas.DataFrame)
        self.assertListEqual(tone_map.index.levels[0].tolist(), ["無極", "趙縣"])
        self.assertTupleEqual(tone_map.loc["無極"].shape, (5, 2))

    def test_get_raw_data_drops_records_without_character(self):
        self.dataset.tone_map
        raw = pandas.DataFrame(
            [
                ("丁", "tiŋ1", None),
                (pandas.NA, "tiŋ1", None),
                ("三", pandas.NA, None),
            ],
            columns=["character", "ipa", "note"],
        )

        with (
            unittest.mock.patch.object(
                dataset.pandas, "read_csv", return_value=raw
            ),
            unittest.mock.patch.object(
                dataset.logger, "warning"
            ) as warning,
        ):
            data = self.dataset._get_raw_data("無極")

        self.assertListEqual(data["character"].tolist(), ["丁"])
        warning.assert_called_once()
        self.assertIn("dropped 2 record(s)", warning.call_args.args[0])

    def test_get_data(self):
        data = self.dataset.get_data("無極")
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 20)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation",
                "tone_category",
                "note"
            ]
        )
        # the readings split into initial, medial, nucleus and coda, and
        # the trailing tone category digits map to tone values, e.g. the
        # sample of the character 丁 reads "tiŋ1"; the pronunciation
        # column composes the syllable and the mapped tone value
        row = data[data["character"] == "丁"].iloc[0]
        self.assertEqual(row["initial"], "t")
        self.assertEqual(row["nucleus"], "i")
        self.assertEqual(row["coda"], "ŋ")
        self.assertEqual(row["tone"], "31")
        self.assertEqual(row["tone_category"], "陰平")
        self.assertEqual(row["pronunciation"], "tiŋ31")

    def test_dialect_ids(self):
        self.assertListEqual(self.dataset.dialect_ids, ["無極", "趙縣"])

    def test_dialects(self):
        dialects = self.dataset.dialects
        self.assertIsInstance(dialects, pandas.DataFrame)
        self.assertListEqual(dialects.index.tolist(), ["無極", "趙縣"])
        self.assertListEqual(
            dialects.columns.tolist(),
            [
                "name",
                "province",
                "city",
                "county",
                "town",
                "village",
                "group",
                "subgroup",
                "cluster",
                "subcluster",
                "spot",
                "latitude",
                "longitude"
            ]
        )

    def test_characters(self):
        chars = self.dataset.characters
        self.assertIsInstance(chars, pandas.DataFrame)
        self.assertGreater(chars.shape[0], 0)
        self.assertIn("character", chars.columns)

    def test_data(self):
        data = self.dataset.data
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 40)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation",
                "tone_category",
                "note"
            ]
        )


class TestBeidazihuiDataset(PatchedTestCase):
    def setUp(self):
        super().setUp()

        self.dataset = dataset.BeidazihuiDataset(
            os.path.join(mock_cache_dir, "beidazihui")
        )

    def test_get_data(self):
        data = self.dataset.get_data("Beijing")
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 5)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )
        # check initial/final/tone parsing, the final split into its
        # segments on demand
        row = data[data["character"] == "丁"].iloc[0]
        self.assertEqual(row["initial"], "t")
        self.assertEqual(row["medial"], "∅")
        self.assertEqual(row["nucleus"], "i")
        self.assertEqual(row["coda"], "ŋ")
        self.assertEqual(row["tone"], "⁵⁵")
        # the recorded final column is kept, and the pronunciation
        # column joins the feature value columns with the zero segments
        # masked out
        self.assertEqual(row["final"], "iŋ")
        self.assertEqual(row["pronunciation"], "tiŋ⁵⁵")
        # non-character entries like "E" are filtered out
        self.assertNotIn("E", data["character"].tolist())

    def test_get_data_tone_pairs(self):
        # a "/" in VALUE marks alternate tone values of one phone,
        # kept as a single tone value
        data = self.dataset.get_data("Guangzhou")
        data = data[data["character"] == "麩"]
        self.assertEqual(data.shape[0], 1)
        self.assertEqual(data["initial"].iloc[0], "f")
        self.assertEqual(data["tone"].iloc[0], "⁵³/⁵⁵")

    def test_get_data_zero_initial(self):
        # an empty first segment in VALUE marks a zero initial
        data = self.dataset.get_data("Beijing")
        row = data[data["character"] == "一"].iloc[0]
        self.assertEqual(row["initial"], "∅")
        self.assertEqual(row["nucleus"], "i")
        self.assertEqual(row["tone"], "⁵⁵")

    def test_get_raw_data_zero_initial_and_tone(self):
        data = self.dataset._characters
        data = data[
            (data["DOCULECT"] == "Beijing")
            & data["CHARACTER"].isin(["一", "丁", "七", "丈", "三"])
        ].copy()
        data.loc[data["CHARACTER"] == "一", "VALUE"] = ".i."
        data.loc[data["CHARACTER"] == "丁", "VALUE"] = "t..⁵⁵"
        data.loc[data["CHARACTER"] == "七", "VALUE"] = pandas.NA
        data.loc[data["CHARACTER"] == "丈", "VALUE"] = ""

        missing_character = data[data["CHARACTER"] == "三"].copy()
        missing_character["CHARACTER"] = pandas.NA
        empty_character = data[data["CHARACTER"] == "三"].copy()
        empty_character["CHARACTER"] = ""
        data = pandas.concat(
            [data, missing_character, empty_character],
            ignore_index=True,
        )
        self.dataset._characters = data

        data = self.dataset._get_raw_data("Beijing").set_index("character")

        self.assertListEqual(data.index.tolist(), ["一", "丁", "三"])
        self.assertEqual(data.loc["一", "initial"], "∅")
        self.assertEqual(data.loc["一", "tone"], "∅")
        self.assertEqual(data.loc["丁", "final"], "∅")
        segments = self.dataset._get_view(
            "Beijing", ["medial", "nucleus", "coda"]
        )
        self.assertEqual(segments.loc[1].tolist(), ["∅", "∅", "∅"])

    def test_get_raw_data_empty_segments_without_placeholder(self):
        data_set = dataset.BeidazihuiDataset(
            os.path.join(mock_cache_dir, "beidazihui"),
            empty_value="",
        )
        data = self.dataset._characters
        data = data[
            (data["DOCULECT"] == "Beijing")
            & (data["CHARACTER"] == "一")
        ].copy()
        data.loc[:, "VALUE"] = ".i."
        data_set._characters = data

        data = data_set._get_raw_data("Beijing").iloc[0]

        self.assertEqual(data["initial"], "")
        self.assertEqual(data["tone"], "")
        self.assertEqual(data["final"], "i")

    def test_get_data_space_segments(self):
        # segments in VALUE may be separated by spaces instead of dots;
        # unlike the two-vowel finals iu and ui, the first vowel of the
        # three-segment final iuː is the medial
        data = self.dataset.get_data("Xiamen")
        row = data[(data["character"] == "丈") & (data["tone"] == "³³")].iloc[0]
        self.assertEqual(row["initial"], "t")
        self.assertEqual(row["medial"], "i")
        self.assertEqual(row["nucleus"], "uː")
        self.assertEqual(row["tone"], "³³")

    def test_get_data_zero_tone(self):
        # an empty final segment in VALUE marks a zero tone
        data = self.dataset.get_data("Xiamen")
        row = data[data["character"] == "冷"].iloc[0]
        self.assertEqual(row["initial"], "l")
        self.assertEqual(row["nucleus"], "ɪ")
        self.assertEqual(row["coda"], "ŋ")
        self.assertEqual(row["tone"], "∅")

    def test_dialect_ids(self):
        self.assertListEqual(
            self.dataset.dialect_ids,
            ["Beijing", "Guangzhou", "Suzhou", "Xiamen"]
        )

    def test_dialects(self):
        dialects = self.dataset.dialects
        self.assertIsInstance(dialects, pandas.DataFrame)
        self.assertListEqual(
            dialects.index.tolist(),
            ["Beijing", "Guangzhou", "Suzhou", "Xiamen"]
        )
        # dialect IDs are the English DOCULECT values in characters.tsv,
        # misparsed rows and historical reconstructions are excluded
        self.assertListEqual(dialects.columns.tolist(), ["name"])
        self.assertListEqual(
            dialects["name"].tolist(),
            ["Beijing", "Guangzhou", "Suzhou", "Xiamen"],
        )

    def test_characters(self):
        chars = self.dataset.characters
        self.assertIsInstance(chars, pandas.DataFrame)
        self.assertGreater(chars.shape[0], 0)
        self.assertIn("character", chars.columns)

    def test_data(self):
        data = self.dataset.data
        self.assertIsInstance(data, pandas.DataFrame)
        # 5 (Beijing) + 1 (Guangzhou) + 5 (Suzhou)
        # + 7 (Xiamen, two samples of 一)
        self.assertEqual(data.shape[0], 19)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation"
            ]
        )


class TestZhongguoyuyanDownloader(PatchedTestCase):
    def setUp(self):
        super().setUp()
        self.downloader = dataset.ZhongguoyuyanDownloader(delay=None)

    def test_get_survey(self):
        data = self.downloader.get_survey()
        self.assertIsInstance(data, str)
        self.assertNotEqual(data, "")

    def test_get_standard(self):
        data = self.downloader.get_standard()
        self.assertIsInstance(data, str)
        self.assertNotEqual(data, "")

    def test_get_point(self):
        data = self.downloader.get_point("06K06")
        self.assertIsInstance(data, str)
        self.assertNotEqual(data, "")


class TestZhongguoyuyanDataset(PatchedTestCase):
    def setUp(self):
        super().setUp()

        self.dataset = dataset.ZhongguoyuyanDataset(
            os.path.join(mock_cache_dir, "zhongguoyuyan"),
            downloader_kwargs={"delay": None}
        )

    def test_get_dialects(self):
        dialects = self.dataset.get_dialects()
        self.assertIsInstance(dialects, pandas.DataFrame)
        self.assertEqual(dialects.shape[0], 2)
        self.assertListEqual(
            dialects.columns.tolist(),
            [
                "name",
                "province",
                "city",
                "county",
                "town",
                "village",
                "group",
                "subgroup",
                "cluster",
                "subcluster",
                "spot",
                "latitude",
                "longitude"
            ]
        )

    def test_get_data(self):
        data = self.dataset.get_data("06K06")
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 20)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation",
                "note"
            ]
        )

    def test_dialect_ids(self):
        self.assertLessEqual(self.dataset.dialect_ids, ["06K06", "06K10"])

    def test_dialects(self):
        dialects = self.dataset.dialects
        self.assertIsInstance(dialects, pandas.DataFrame)
        self.assertEqual(dialects.shape[0], 2)
        self.assertListEqual(
            dialects.columns.tolist(),
            [
                "name",
                "province",
                "city",
                "county",
                "town",
                "village",
                "group",
                "subgroup",
                "cluster",
                "subcluster",
                "spot",
                "latitude",
                "longitude"
            ]
        )

    def test_characters(self):
        chars = self.dataset.characters
        self.assertIsInstance(chars, pandas.DataFrame)
        self.assertGreater(chars.shape[0], 0)
        self.assertIn("character", chars.columns)

    def test_data(self):
        data = self.dataset.data
        self.assertIsInstance(data, pandas.DataFrame)
        self.assertEqual(data.shape[0], 40)
        self.assertListEqual(
            data.columns.tolist(),
            [
                "did",
                "cid",
                "character",
                "initial",
                "medial",
                "nucleus",
                "coda",
                "tone",
                "final",
                "pronunciation",
                "note"
            ]
        )
