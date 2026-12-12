# -*- coding: utf-8 -*-

"""
Common fixtures and mocks of the test suite.
"""

__author__ = "黄艺华 <lernanto@foxmail.com>"


import unittest
import unittest.mock
import functools
import io
import os
import openpyxl
import urllib.error
import urllib.request
import zipfile
import pandas

import mock_file_system


# the virtual file system of the mocks: patch mounts a fresh file
# system at the mount point and fills it with the mock dataset files,
# and every file system access under the mount point is routed to it.
# the mount point is absolute and deliberately not existing: "X:" is
# chosen as the drive on Windows so that a real file system access
# leaking to the mounted paths fails loudly, and patch fails fast
# when the mount point exists on the real file system
mount_point = ("X:" if os.name == "nt" else "") + os.sep + "sincomp"
mock_dataset_dir = os.path.join(mount_point, "datasets")
mock_data_dir = os.path.join(mount_point, "data")
mock_cache_dir = os.path.join(mount_point, "cache")

# the long-form samples of both mock datasets, holding the dialect ID,
# the character ID, the character and the values of all the pronunciation
# columns: the initial, medial, nucleus, coda and tone features with the
# zero segments marked by the ∅ placeholder, and the recorded final and
# pronunciation columns
_LONG_DATA_FRAMES = [
    pandas.DataFrame(
        [
            ("08533", "0024", "火", "x", "∅", "u", "∅", "533", "u", "xu533"),
            ("08533", "0028", "把", "p", "∅", "u", "∅", "533", "u", "pu533"),
            ("08533", "0046", "车", "tɕh", "i", "ɒ", "∅", "45", "iɒ", "tɕhiɒ45"),
            ("08533", "0054", "花", "x", "∅", "ɒ", "∅", "45", "ɒ", "xɒ45"),
            ("08533", "0059", "铺", "ph", "u", "ə", "∅", "45", "uə", "phuə45"),
            ("08533", "0108", "数", "s", "u", "ə", "∅", "334", "uə", "suə334"),
            ("08533", "0163", "西", "ɕ", "i", "ɛ", "∅", "45", "iɛ", "ɕiɛ45"),
            ("08533", "0212", "比", "p", "∅", "i", "∅", "533", "i", "pi533"),
            ("08533", "0346", "富", "f", "u", "ə", "∅", "334", "uə", "fuə334"),
            ("08533", "0454", "习", "ʑ", "∅", "i", "ʔ", "23", "iʔ", "ʑiʔ23"),
            ("08533", "0517", "撤", "tɕh", "i", "ɛ", "ʔ", "5", "iɛʔ", "tɕhiɛʔ5"),
            ("08533", "0520", "热", "ȵ", "i", "ɛ", "ʔ", "23", "iɛʔ", "ȵiɛʔ23"),
            ("08533", "0538", "肩", "∅", "i", "ɛ̃", "∅", "45", "iɛ̃", "iɛ̃45"),
            ("08533", "0563", "算", "s", "∅", "ɛ̃", "∅", "334", "ɛ̃", "sɛ̃334"),
            ("08533", "0765", "放", "f", "∅", "ɔ", "ŋ", "334", "ɔŋ", "fɔŋ334"),
            ("08533", "0819", "力", "l", "∅", "i", "ʔ", "23", "iʔ", "liʔ23"),
            ("08533", "0860", "病", "b", "∅", "i", "ŋ", "213", "iŋ", "biŋ213"),
            ("08533", "0913", "荣", "∅", "i", "ɔ", "ŋ", "221", "iɔŋ", "iɔŋ221"),
            ("08533", "0947", "宋", "s", "∅", "ə", "ŋ", "334", "əŋ", "səŋ334"),
            ("08533", "0981", "重", "dʑ", "i", "ɔ", "ŋ", "13", "iɔŋ", "dʑiɔŋ13"),
            ("23C57", "0024", "火", "ɦ", "u", "ɛ", "∅", "31", "uɛ", "ɦuɛ31"),
            ("23C57", "0028", "把", "ɓ", "∅", "ɛ", "∅", "31", "ɛ", "ɓɛ31"),
            ("23C57", "0028", "把", "ɓ", "u", "ɛ", "∅", "31", "uɛ", "ɓuɛ31"),
            ("23C57", "0046", "车", "s", "i", "a", "∅", "44", "ia", "sia44"),
            ("23C57", "0046", "车", "k", "∅", "i", "∅", "44", "i", "ki44"),
            ("23C57", "0054", "花", "ɦ", "u", "ɛ", "∅", "44", "uɛ", "ɦuɛ44"),
            ("23C57", "0059", "铺", "ph", "∅", "u", "∅", "44", "u", "phu44"),
            ("23C57", "0107", "数", "θ", "i", "a", "u", "24", "iau", "θiau24"),
            ("23C57", "0108", "数", "θ", "i", "a", "u", "24", "iau", "θiau24"),
            ("23C57", "0163", "西", "θ", "∅", "a", "i", "44", "ai", "θai44"),
            ("23C57", "0212", "比", "ɓ", "∅", "i", "∅", "31", "i", "ɓi31"),
            ("23C57", "0346", "富", "ph", "∅", "u", "∅", "24", "u", "phu24"),
            ("23C57", "0454", "习", "ts", "∅", "ɛ", "k", "2", "ɛk", "tsɛk2"),
            ("23C57", "0517", "撤", "s", "∅", "ɛ", "k", "5", "ɛk", "sɛk5"),
            ("23C57", "0520", "热", "dz", "u", "a", "∅", "31", "ua", "dzua31"),
            ("23C57", "0520", "热", "dz", "∅", "i", "k", "2", "ik", "dzik2"),
            ("23C57", "0538", "肩", "k", "∅", "a", "i", "44", "ai", "kai44"),
            ("23C57", "0563", "算", "θ", "∅", "u", "i", "24", "ui", "θui24"),
            ("23C57", "0563", "算", "θ", "u", "a", "ŋ", "24", "uaŋ", "θuaŋ24"),
            ("23C57", "0765", "放", "ɓ", "∅", "a", "ŋ", "24", "aŋ", "ɓaŋ24"),
            ("23C57", "0819", "力", "l", "∅", "a", "k", "2", "ak", "lak2"),
            ("23C57", "0860", "病", "ɓ", "∅", "ɛ", "∅", "44", "ɛ", "ɓɛ44"),
            ("23C57", "0913", "荣", "dz", "i", "ɔ", "ŋ", "22", "iɔŋ", "dziɔŋ22"),
            ("23C57", "0947", "宋", "θ", "∅", "ɔ", "ŋ", "24", "ɔŋ", "θɔŋ24"),
            ("23C57", "0947", "宋", "t", "∅", "a", "ŋ", "24", "aŋ", "taŋ24"),
            ("23C57", "0981", "重", "ɗ", "i", "a", "ŋ", "22", "iaŋ", "ɗiaŋ22"),
            ("23C57", "0981", "重", "ɗ", "∅", "a", "ŋ", "42", "aŋ", "ɗaŋ42"),
        ],
        columns=[
            "did", "cid", "character", "initial", "medial", "nucleus",
            "coda", "tone", "final", "pronunciation",
        ],
    ),
    pandas.DataFrame(
        [
            ("28E71", "0024", "火", "x", "u", "o", "∅", "53", "uo", "xuo53"),
            ("28E71", "0028", "把", "p", "∅", "a", "∅", "53", "a", "pa53"),
            ("28E71", "0046", "车", "tʂh", "ʅ", "ə", "∅", "31", "ʅə", "tʂhʅə31"),
            ("28E71", "0054", "花", "x", "u", "a", "∅", "31", "ua", "xua31"),
            ("28E71", "0059", "铺", "ph", "∅", "u", "∅", "31", "u", "phu31"),
            ("28E71", "0107", "数", "ʂ", "∅", "ʅ", "∅", "53", "ʅ", "ʂʅ53"),
            ("28E71", "0108", "数", "ʂ", "∅", "ʅ", "∅", "44", "ʅ", "ʂʅ44"),
            ("28E71", "0163", "西", "s", "∅", "i", "∅", "31", "i", "si31"),
            ("28E71", "0212", "比", "p", "∅", "i", "∅", "53", "i", "pi53"),
            ("28E71", "0346", "富", "f", "∅", "u", "∅", "44", "u", "fu44"),
            ("28E71", "0454", "习", "s", "∅", "i", "∅", "24", "i", "si24"),
            ("28E71", "0517", "撤", "tʂh", "ʅ", "ə", "∅", "53", "ʅə", "tʂhʅə53"),
            ("28E71", "0520", "热", "ʐ", "ʅ", "ə", "∅", "31", "ʅə", "ʐʅə31"),
            ("28E71", "0538", "肩", "tɕ", "i", "æ̃", "∅", "31", "iæ̃", "tɕiæ̃31"),
            ("28E71", "0563", "算", "s", "u", "æ̃", "∅", "44", "uæ̃", "suæ̃44"),
            ("28E71", "0765", "放", "f", "∅", "ɑ", "ŋ", "44", "ɑŋ", "fɑŋ44"),
            ("28E71", "0819", "力", "l", "∅", "i", "∅", "31", "i", "li31"),
            ("28E71", "0860", "病", "p", "∅", "i", "ŋ", "44", "iŋ", "piŋ44"),
            ("28E71", "0913", "荣", "∅", "∅", "y", "ŋ", "24", "yŋ", "yŋ24"),
            ("28E71", "0947", "宋", "s", "∅", "u", "ŋ", "44", "uŋ", "suŋ44"),
            ("28E71", "0981", "重", "tʂ", "∅", "ə", "ŋ", "44", "əŋ", "tʂəŋ44"),
            ("35H18", "0024", "火", "x", "∅", "o", "∅", "21", "o", "xo21"),
            ("35H18", "0028", "把", "p", "∅", "a", "∅", "21", "a", "pa21"),
            ("35H18", "0046", "车", "tɕh", "i", "a", "∅", "35", "ia", "tɕhia35"),
            ("35H18", "0054", "花", "f", "∅", "a", "∅", "35", "a", "fa35"),
            ("35H18", "0059", "铺", "ph", "∅", "u", "∅", "35", "u", "phu35"),
            ("35H18", "0107", "数", "s", "∅", "u", "∅", "21", "u", "su21"),
            ("35H18", "0108", "数", "s", "∅", "u", "∅", "55", "u", "su55"),
            ("35H18", "0163", "西", "ɕ", "∅", "i", "∅", "35", "i", "ɕi35"),
            ("35H18", "0212", "比", "p", "∅", "i", "∅", "21", "i", "pi21"),
            ("35H18", "0346", "富", "f", "∅", "u", "∅", "55", "u", "fu55"),
            ("35H18", "0454", "习", "ɕ", "i", "e", "∅", "53", "ie", "ɕie53"),
            ("35H18", "0517", "撤", "tɕh", "i", "e", "∅", "53", "ie", "tɕhie53"),
            ("35H18", "0520", "热", "ɲ", "i", "e", "∅", "53", "ie", "ɲie53"),
            ("35H18", "0538", "肩", "k", "∅", "a", "ŋ", "35", "aŋ", "kaŋ35"),
            ("35H18", "0563", "算", "s", "u", "ə", "n", "55", "uən", "suən55"),
            ("35H18", "0765", "放", "f", "∅", "o", "ŋ", "55", "oŋ", "foŋ55"),
            ("35H18", "0819", "力", "l", "∅", "i", "∅", "35", "i", "li35"),
            ("35H18", "0860", "病", "ph", "i", "a", "ŋ", "55", "iaŋ", "phiaŋ55"),
            ("35H18", "0913", "荣", "∅", "i", "ɔ", "ŋ", "13", "ioŋ", "iɔŋ13"),
            ("35H18", "0947", "宋", "s", "∅", "o", "ŋ", "55", "oŋ", "soŋ55"),
            ("35H18", "0981", "重", "tɕh", "i", "ɔ", "ŋ", "35", "ioŋ", "tɕhioŋ35"),
        ],
        columns=[
            "did", "cid", "character", "initial", "medial", "nucleus",
            "coda", "tone", "final", "pronunciation",
        ],
    ),
]

# the sound-change rules, one rule per pronunciation column, in the
# style of the zhongguoyuyan rules: each rule states that the samples
# of two categories of historical phonology share the value of one
# pronunciation column
_RULES = pandas.DataFrame(
    [
        {
            "name": "徹三=昌",
            "feature": "initial",
            "cid1": ["0517"],
            "cid2": ["0046"],
        },
        {
            "name": "蟹開三四=止開三四",
            "feature": "final",
            "cid1": ["0163"],
            "cid2": ["0212"],
        },
        {
            "name": "全濁上=陽去",
            "feature": "tone",
            "cid1": ["0981"],
            "cid2": ["0860"],
        },
        {
            "name": "先四=齊四",
            "feature": "medial",
            "cid1": ["0538"],
            "cid2": ["0163"],
        },
        {
            "name": "模=虞",
            "feature": "nucleus",
            "cid1": ["0059", "0108"],
            "cid2": ["0346"],
        },
        {
            "name": "緝=薛",
            "feature": "coda",
            "cid1": ["0454"],
            "cid2": ["0517", "0520"],
        },
        {
            "name": "比=鋪",
            "feature": "pronunciation",
            "cid1": ["0212"],
            "cid2": ["0059"],
        },
    ],
    index=pandas.Series(
        ["r1", "r2", "r3", "r4", "r5", "r6", "r7"], name="id"
    ),
)

# the CSV contents of the mock dataset files.
_PRESET_FILES = [
    (
        os.path.join("datasets", "custom_dataset1", "08533.csv"),
        """\
did,character,cid,initial,medial,nucleus,coda,tone
08533,火,0024,x,∅,u,∅,533
08533,把,0028,p,∅,u,∅,533
08533,车,0046,tɕh,i,ɒ,∅,45
08533,花,0054,x,∅,ɒ,∅,45
08533,铺,0059,ph,u,ə,∅,45
08533,数,0108,s,u,ə,∅,334
08533,西,0163,ɕ,i,ɛ,∅,45
08533,比,0212,p,∅,i,∅,533
08533,富,0346,f,u,ə,∅,334
08533,习,0454,ʑ,∅,i,ʔ,23
08533,撤,0517,tɕh,i,ɛ,ʔ,5
08533,热,0520,ȵ,i,ɛ,ʔ,23
08533,肩,0538,∅,i,ɛ̃,∅,45
08533,算,0563,s,∅,ɛ̃,∅,334
08533,放,0765,f,∅,ɔ,ŋ,334
08533,力,0819,l,∅,i,ʔ,23
08533,病,0860,b,∅,i,ŋ,213
08533,荣,0913,∅,i,ɔ,ŋ,221
08533,宋,0947,s,∅,ə,ŋ,334
08533,重,0981,dʑ,i,ɔ,ŋ,13
""".encode("utf-8"),
    ),
    (
        os.path.join("datasets", "custom_dataset1", "23C57.csv"),
        """\
did,character,cid,initial,medial,nucleus,coda,tone
23C57,火,0024,ɦ,u,ɛ,∅,31
23C57,把,0028,ɓ,∅,ɛ,∅,31
23C57,把,0028,ɓ,u,ɛ,∅,31
23C57,车,0046,s,i,a,∅,44
23C57,车,0046,k,∅,i,∅,44
23C57,花,0054,ɦ,u,ɛ,∅,44
23C57,铺,0059,ph,∅,u,∅,44
23C57,数,0107,θ,i,a,u,24
23C57,数,0108,θ,i,a,u,24
23C57,西,0163,θ,∅,a,i,44
23C57,比,0212,ɓ,∅,i,∅,31
23C57,富,0346,ph,∅,u,∅,24
23C57,习,0454,ts,∅,ɛ,k,2
23C57,撤,0517,s,∅,ɛ,k,5
23C57,热,0520,dz,u,a,∅,31
23C57,热,0520,dz,∅,i,k,2
23C57,肩,0538,k,∅,a,i,44
23C57,算,0563,θ,∅,u,i,24
23C57,算,0563,θ,u,a,ŋ,24
23C57,放,0765,ɓ,∅,a,ŋ,24
23C57,力,0819,l,∅,a,k,2
23C57,病,0860,ɓ,∅,ɛ,∅,44
23C57,荣,0913,dz,i,ɔ,ŋ,22
23C57,宋,0947,θ,∅,ɔ,ŋ,24
23C57,宋,0947,t,∅,a,ŋ,24
23C57,重,0981,ɗ,i,a,ŋ,22
23C57,重,0981,ɗ,∅,a,ŋ,42
""".encode("utf-8"),
    ),
    (
        os.path.join("datasets", "custom_dataset2", "28E71.csv"),
        """\
did,character,cid,initial,medial,nucleus,coda,tone
28E71,火,0024,x,u,o,∅,53
28E71,把,0028,p,∅,a,∅,53
28E71,车,0046,tʂh,ʅ,ə,∅,31
28E71,花,0054,x,u,a,∅,31
28E71,铺,0059,ph,∅,u,∅,31
28E71,数,0107,ʂ,∅,ʅ,∅,53
28E71,数,0108,ʂ,∅,ʅ,∅,44
28E71,西,0163,s,∅,i,∅,31
28E71,比,0212,p,∅,i,∅,53
28E71,富,0346,f,∅,u,∅,44
28E71,习,0454,s,∅,i,∅,24
28E71,撤,0517,tʂh,ʅ,ə,∅,53
28E71,热,0520,ʐ,ʅ,ə,∅,31
28E71,肩,0538,tɕ,i,æ̃,∅,31
28E71,算,0563,s,u,æ̃,∅,44
28E71,放,0765,f,∅,ɑ,ŋ,44
28E71,力,0819,l,∅,i,∅,31
28E71,病,0860,p,∅,i,ŋ,44
28E71,荣,0913,∅,∅,y,ŋ,24
28E71,宋,0947,s,∅,u,ŋ,44
28E71,重,0981,tʂ,∅,ə,ŋ,44
""".encode("utf-8"),
    ),
    (
        os.path.join("datasets", "custom_dataset2", "35H18.csv"),
        """\
did,character,cid,initial,medial,nucleus,coda,tone
35H18,火,0024,x,∅,o,∅,21
35H18,把,0028,p,∅,a,∅,21
35H18,车,0046,tɕh,i,a,∅,35
35H18,花,0054,f,∅,a,∅,35
35H18,铺,0059,ph,∅,u,∅,35
35H18,数,0107,s,∅,u,∅,21
35H18,数,0108,s,∅,u,∅,55
35H18,西,0163,ɕ,∅,i,∅,35
35H18,比,0212,p,∅,i,∅,21
35H18,富,0346,f,∅,u,∅,55
35H18,习,0454,ɕ,i,e,∅,53
35H18,撤,0517,tɕh,i,e,∅,53
35H18,热,0520,ɲ,i,e,∅,53
35H18,肩,0538,k,∅,a,ŋ,35
35H18,算,0563,s,u,ə,n,55
35H18,放,0765,f,∅,o,ŋ,55
35H18,力,0819,l,∅,i,∅,35
35H18,病,0860,ph,i,a,ŋ,55
35H18,荣,0913,∅,i,ɔ,ŋ,13
35H18,宋,0947,s,∅,o,ŋ,55
35H18,重,0981,tɕh,i,ɔ,ŋ,35
""".encode("utf-8"),
    ),
    (
        os.path.join("datasets", "ccr_dialects.csv"),
        """\
方言,區,片／小區,小片,方言點,資料筆數,緯度,經度,編號
官話,北京官話,京師片,,北京,3330,39.904214,116.407413,027
晉語,,并州片,,婁煩,221,38.067250,111.797435,072
""".encode("utf-8"),
    ),
    (
        os.path.join("data", "rules.json"),
        """\
[
    {
        "id": "r1",
        "name": "徹三=昌",
        "feature": "initial",
        "cid1": [
            "0517"
        ],
        "cid2": [
            "0046"
        ]
    },
    {
        "id": "r2",
        "name": "蟹開三四=止開三四",
        "feature": "final",
        "cid1": [
            "0163"
        ],
        "cid2": [
            "0212"
        ]
    },
    {
        "id": "r3",
        "name": "全濁上=陽去",
        "feature": "tone",
        "cid1": [
            "0981"
        ],
        "cid2": [
            "0860"
        ]
    },
    {
        "id": "r4",
        "name": "先四=齊四",
        "feature": "medial",
        "cid1": [
            "0538"
        ],
        "cid2": [
            "0163"
        ]
    },
    {
        "id": "r5",
        "name": "模=虞",
        "feature": "nucleus",
        "cid1": [
            "0059",
            "0108"
        ],
        "cid2": [
            "0346"
        ]
    },
    {
        "id": "r6",
        "name": "緝=薛",
        "feature": "coda",
        "cid1": [
            "0454"
        ],
        "cid2": [
            "0517",
            "0520"
        ]
    },
    {
        "id": "r7",
        "name": "比=鋪",
        "feature": "pronunciation",
        "cid1": [
            "0212"
        ],
        "cid2": [
            "0059"
        ]
    }
]
""".encode("utf-8"),
    ),
]

# in-memory fixtures of the downloaded dataset archives
_BEIDAZIHUI_CHARACTERS_TSV = """\
CHARACTER\tPINYIN\tDOCULECT\tVALUE\tSEGMENTS\tWENBAI_YIDU
一\tyī\tBeijing\t.i.⁵⁵\ti ⁵⁵\t1
丁\tdīng\tBeijing\tt.i.ŋ.⁵⁵\tt i ŋ ⁵⁵\t1
七\tqī\tBeijing\tʨʰ.i.⁵⁵\ttɕʰ i ⁵⁵\t1
丈\tzhàng\tBeijing\ttʂ.a.ŋ.⁵¹\tʈʂ a ŋ ⁵¹\t1
三\tsān\tBeijing\ts.a.ŋ.⁵⁵\tts a ŋ ⁵⁵\t1
一\tyī\tGuangzhou\t.j.ɐ.t.⁵\tj ɐ t ⁵\t1
麩\tfū\tGuangzhou\tf.u.⁵³/⁵⁵\tf u ⁵³/⁵⁵\t1
E\tE\tBeijing\t.ɛ.¹\tɛ ¹\t1
一\tyī\tSuzhou\t.i.ɤ.ʔ.⁴\ti ɤ ʔ ⁴\t1
丁\tdīng\tSuzhou\tt.i.n.⁴⁴\tt i n ⁴⁴\t1
七\tqī\tSuzhou\tʦʰ.i.ɤ.ʔ.⁴\ttsʰ i ɤ ʔ ⁴\t1
丈\tzhàng\tSuzhou\tz.a.ŋ.³¹\tz a ŋ ³¹\t1
三\tsān\tSuzhou\ts.a.ŋ.⁵¹\tts a ŋ ⁵¹\t1
一\tyī\tXiamen\t.i.t.³²\ti t ³²\t1
一\tyī\tXiamen\tʦ.i.t.³²\tts i t ³²\t1
丁\tdīng\tXiamen\tt.ɪ.ŋ.⁵⁵\tt ɪ ŋ ⁵⁵\t1
七\tqī\tXiamen\tʦʰ.i.t.³²\ttsʰ i t ³²\t1
丈\tzhàng\tXiamen\tt.a.¹¹\tt a ¹¹\t1
丈\tzhàng\tXiamen\tt.i.uː ³³\tt i uː ³³\t1
冷\tlěng\tXiamen\tl.ɪ.ŋ.\tl ɪ ŋ\t1
腸\tcháng\t腸\ttʂ.a.n.³¹\tʈʂ a n ³¹\t1
Zhongyuan_Yinyun\t中原音韻\tZhongyuan_Yinyun\tʧ.a.u.Q\tʧ a u Q\t1
"""

_MCPDICT_DETAIL = """\
{
  "無極": {
    "語言": "無極話",
    "簡稱": "無極",
    "文件名": "无极.xlsx",
    "文件格式": "縣志",
    "跳過行數": 0,
    "地圖集二排序": "BCBA-001",
    "地圖集二顏色": "#F5A4B6",
    "地圖集二分區": "冀魯官話-石濟片-趙深小片,冀魯官話",
    "音典排序": "B1-002",
    "音典顏色": "#A22041",
    "音典分區": "華北-燕趙,燕趙",
    "陳邡排序": "1-A1-1-A",
    "陳邡顏色": "#800000",
    "陳邡分區": "切韵支-北方群-河北话-河北片,河北,,,切韻方言,河北,唱和圖,,,,",
    "俞銓（正心）排序": "1-A1-1-A",
    "俞銓（正心）顏色": "#800000",
    "俞銓（正心）分區": "切韻支-北方羣-河北話-河北片",
    "省": "河北",
    "市": "石家莊",
    "縣": "無極",
    "鎮": "",
    "村": "",
    "地點": "河北石家莊無極",
    "版本": "2022-03-15",
    "經緯度": "114.982728,38.185232",
    "級別": "0",
    "錄入人": "鶩高赭紗匕",
    "參考資料": "《河北无极方言同音字汇》",
    "說明": null,
    "簡繁": "簡",
    "聲調": "{\\"1\\": [\\"31\\", \\"1\\", \\"1a\\", \\"陰平\\", \\"꜀\\"], \
\\"2\\": [\\"213\\", \\"2\\", \\"1b\\", \\"陽平\\", \\"꜁\\"], \
\\"3\\": [\\"35\\", \\"3\\", \\"2\\", \\"上\\", \\"꜂\\"], \
\\"5\\": [\\"51\\", \\"5\\", \\"3a\\", \\"陰去\\", \\"꜄\\"], \
\\"6\\": [\\"353\\", \\"6\\", \\"3b\\", \\"陽去\\", \\"꜅\\"]}"
  },
  "趙縣": {
    "語言": "趙縣話",
    "簡稱": "趙縣",
    "文件名": "赵县.xlsx",
    "文件格式": "縣志",
    "跳過行數": 0,
    "地圖集二排序": "BCBA-002",
    "地圖集二顏色": "#F5A4B6",
    "地圖集二分區": "冀魯官話-石濟片-趙深小片,冀魯官話",
    "音典排序": "B1-003",
    "音典顏色": "#A22041",
    "音典分區": "華北-燕趙,燕趙",
    "陳邡排序": "1-A1-1-A",
    "陳邡顏色": "#800000",
    "陳邡分區": "切韵支-北方群-河北话-河北片,河北,,,切韻方言,河北,唱和圖,,,,",
    "俞銓（正心）排序": "1-A1-1-A",
    "俞銓（正心）顏色": "#800000",
    "俞銓（正心）分區": "切韻支-北方羣-河北話-河北片",
    "省": "河北",
    "市": "石家莊",
    "縣": "趙縣",
    "鎮": "",
    "村": "",
    "地點": "河北石家莊趙縣",
    "版本": "2022-03-09",
    "經緯度": "114.769961,37.749137",
    "級別": "3",
    "錄入人": "鶩高赭紗匕",
    "參考資料": "《河北赵县方言语音研究》",
    "說明": null,
    "簡繁": "簡",
    "聲調": "{\\"1\\": [\\"213\\", \\"1\\", \\"1a\\", \\"陰平\\", \\"꜀\\"], \
\\"2\\": [\\"53\\", \\"2\\", \\"1b\\", \\"陽平\\", \\"꜁\\"], \
\\"3\\": [\\"55\\", \\"3\\", \\"2\\", \\"上\\", \\"꜂\\"], \
\\"5\\": [\\"51\\", \\"5\\", \\"3\\", \\"去\\", \\"꜄\\"]}"
  }
}
"""

_MCPDICT_WUJI_TSV = """\
#漢字\t音標\t解釋
一\ti2\t
丁\ttiŋ1\t
七\ttsʰi2\t
万\tuãn6\t
丈\ttʂɑŋ6\t～母娘
三\tsãn1\t
上\tʂɑŋ6\t～去
下\tɕiɑ6\t～头
不\tpu2\t
丑\ttʂʰəu3\t
專\ttʂuãn1\t
世\tʂʅ5\t
丘\ttɕʰiəu1\t
丙\tpiŋ3\t
業\tiɛ5\t
叢\ttsʰuŋ2\t
東\ttuŋ1\t
絲\tsɿ1\t
丟\ttiəu1\t
兩\tliɑŋ3\t～块钱"""

_MCPDICT_ZHAOXIAN_TSV = """\
#漢字\t音標\t解釋
一\ti1\t
一\tʂʅ2\t
丁\ttiəŋ1\t
七\ttʰi1\t一～：人死后七天祭祀第一次
万\tvæⁿ5\t
丈\ttʂɔ̃5\t
三\tsæⁿ1\t～片嘴儿：能说会道
上\tʂɔ̃5\t
下\tɕia5\t
不\tpu1\t
与\ty3\t给 ～
丐\tkæ5\t乞～
丑\ttʂʰəu3\t
專\ttʂuæⁿ1\t
且\ttsʰiɤ1\t
丕\tpʰi1\t
世\tʂʅ5\t
丘\ttɕʰiəu1\t
丙\tpiəŋ3\t
業\tiɤ5\t"""

# the archive member names hold raw Big5 bytes misdecoded by zipfile
# as CP437, which the dataset loader re-decodes with Big5; the normal
# Chinese file names are converted to the misdecoded form here
_CCR_027_FILENAME = "027 北京官話_北京.xlsx".encode("big5").decode("cp437")
_CCR_072_FILENAME = "072 晉語_婁煩.xlsx".encode("big5").decode("cp437")
_CCR_027_ROWS = [
    [None, "字號", "字", "聲母", "韻母", "調值", "調類", "備註"],
    ["0", "1", "東", "t", "uŋ", "55", "陰平", None],
    ["1", "11", "凍", "t", "uŋ", "51", "去", None],
    ["2", "18", "同", "tʰ", "uŋ", "35", "陽平", None],
    ["3", "20", "童", "tʰ", "uŋ", "35", "陽平", None],
    ["4", "22", "銅", "tʰ", "uŋ", "35", "陽平", None],
    ["5", "23", "桐", "tʰ", "uŋ", "35", "陽平", None],
    ["6", "28", "筒", "tʰ", "uŋ", "214", "上", None],
    ["7", "29", "瞳", "tʰ", "uŋ", "35", "陽平", None],
    ["8", "63", "中", "tʂ", "uŋ", "55", "陰平", "當中"],
    ["9", "64", "衷", "tʂ", "uŋ", "55", "陰平", None],
    ["10", "65", "忠", "tʂ", "uŋ", "55", "陰平", None],
    ["11", "67", "蟲", "tʂʰ", "uŋ", "35", "陽平", None],
    ["12", "75", "終", "tʂ", "uŋ", "55", "陰平", None],
    ["13", "76", "眾", "tʂ", "uŋ", "51", "去", None],
    ["14", "92", "盅", "tʂ", "uŋ", "55", "陰平", "語料作「職容切」"],
    ["15", "93", "崇", "tʂʰ", "uŋ", "35", "陽平", None],
    ["16", "106", "戎", "ʐ", "uŋ", "35", "上", None],
    ["17", "106", "戎", None, None, None, "陽平", None],
    ["18", "114", "絨", "ʐ", "uŋ", "35", "陽平", None],
    ["19", "115", "弓", "k", "uŋ", "55", "陰平", None],
]
_CCR_072_ROWS = [
    [None, "字號", "字", "聲母", "韻母", "調值", "調類", "備註"],
    ["0", "65", "忠", "pf", "ə̃", "22", "平聲", None],
    ["1", "140", "窮", "tɕʰ", "yə̃", "22", "平聲", None],
    ["2", "150", "風", "f", "̃ə̃", "22", "平聲", None],
    ["3", "262", "紅", "x", "uə̃", "22", "平聲", None],
    ["4", "361", "冬", "t", "uə̃", "22", "平聲", None],
    ["5", "401", "農", "n", "ə̃", "22", "平聲", None],
    ["6", "445", "龍", "l", "uə̃", "22", "平聲", None],
    ["7", "510", "封", "f", "̃ə̃", "22", "平聲", None],
    ["8", "706", "邦", "p", "əɯ", "22", "平聲", None],
    ["9", "725", "雙", "f", "uəɯ", "22", "平聲", None],
    ["10", "917", "隨", "s", "uei", "22", "平聲", None],
    ["11", "1018", "兒", "0", "ər", "22", "平聲", None],
    ["12", "1193", "知", "tʂ", "ʅ", "22", "平聲", "知道。"],
    ["13", "1288", "姨", "0", "i", "22", "平聲", None],
    ["14", "1314", "師", "s", "ɿ", "22", "平聲", None],
    ["15", "1344", "資", "ts", "ɿ", "22", "平聲", None],
    ["16", "1358", "飢", "tɕ", "i", "22", "平聲", "飢餓。"],
    ["17", "1410", "遲", "tʂʰ", "ʅ", "22", "平聲", None],
    ["18", "1661", "時", "s", "ɿ", "22", "平聲", None],
    ["19", "1668", "疑", "0", "i", "22", "平聲", None],
]


def gen_long_with_characters():
    """Yield the long-form samples of the mock datasets with characters.

    Each yielded table is a copy, so that mutations by the tested
    code cannot leak into the shared sample data of other tests.

    The samples of one dataset are its dialect CSV files concatenated
    in file order, with the columns ``did``, ``cid``, ``character``,
    ``initial``, ``medial``, ``nucleus``, ``coda``, ``tone``,
    ``final`` and ``pronunciation``, one row per sample. The feature
    columns hold the values of the corresponding features, with the
    zero segments marked by the ∅ placeholder; the ``final`` and
    ``pronunciation`` columns hold the recorded finals and whole
    syllables. Callers select the columns they need from the yielded
    tables. Rows of a character not recorded by a dialect are
    missing, just like in the original CSV files.
    """

    yield from (data.copy() for data in _LONG_DATA_FRAMES)


def gen_long():
    """Yield the long-form samples of the mock datasets.

    Like :func:`gen_long_with_characters` without the ``character``
    column.
    """

    yield from (data.drop(columns=["character"]) for data in gen_long_with_characters())


def make_long():
    """Build the long-form samples of the first mock dataset.

    Returns
    -------
    pandas.DataFrame
        Long-form table with the columns ``did``, ``cid``,
        ``initial``, ``medial``, ``nucleus``, ``coda``, ``tone``,
        ``final`` and ``pronunciation``, one row per sample.
    """

    return next(gen_long())


def make_long_with_characters():
    """Build the long-form samples of the first mock dataset with characters.

    Returns
    -------
    pandas.DataFrame
        Long-form table with the columns ``did``, ``cid``,
        ``character``, ``initial``, ``medial``, ``nucleus``,
        ``coda``, ``tone``, ``final`` and ``pronunciation``, one row
        per sample.
    """

    return next(gen_long_with_characters())


@functools.lru_cache(maxsize=1)
def _make_wide():
    """Build the shared wide feature table of the first mock dataset.

    The table is cached and shared across tests, so it must not be
    mutated; :func:`make_wide` hands out copies instead.
    """

    data = make_long()
    features = [
        "initial",
        "medial",
        "nucleus",
        "coda",
        "tone",
        "final",
        "pronunciation",
    ]
    wide = data.pivot_table(
        values=features,
        index="cid",
        columns="did",
        aggfunc=lambda values: " ".join(values),
    )
    # put the dialect level first and order the column groups like the
    # CSV files of the mock dataset: one feature column group per
    # dialect, in dialect and feature order of the source samples
    dids = wide.columns.get_level_values("did").unique()
    wide = wide.swaplevel(axis=1).reindex(
        columns=pandas.MultiIndex.from_tuples(
            (did, feature) for did in dids for feature in features
        )
    ).fillna("")
    wide.columns = wide.columns.set_names([None, None])
    return wide


def make_wide():
    """Build the wide feature table of the first mock dataset.

    The table is pivoted from the long-form samples of
    :func:`make_long`: one row per character ID and one (dialect,
    feature) column group per dialect, holding every pronunciation
    column of the mock samples, i.e. the initial, medial, nucleus,
    coda, tone, final and pronunciation columns in this order.
    Callers select the feature groups they need, e.g. through
    ``pandas.IndexSlice``. When a character has several samples in
    one dialect, their feature values are joined with a single space,
    as done by the CLI adapters, and characters not recorded by a
    dialect hold empty cells.

    Returns
    -------
    pandas.DataFrame
        A copy of the cached wide table, safe to mutate.
    """

    return _make_wide().copy()


def make_rules():
    """Build rules matching the first mock dataset."""

    return _RULES


def _make_zip(files: dict[str, str | bytes]) -> bytes:
    """Build a zip archive in memory."""

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)

    return buffer.getvalue()


def _make_xlsx(rows: list[list[str | None]]) -> bytes:
    """Build a minimal xlsx workbook in memory."""

    workbook = openpyxl.Workbook()
    for row in rows:
        workbook.active.append(row)

    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


@functools.lru_cache(maxsize=None)
def _get_payload(url: str) -> bytes:
    """Return the in-memory zip payload of a mocked download URL.

    The payload of every supported archive is built on the first
    request and cached, mirroring the contents of the former tests/data
    zip fixtures. The cached bytes are immutable and shared across
    tests, which makes the process-level cache safe.

    Parameters
    ----------
    url : str
        The download URL.

    Returns
    -------
    bytes
        The content of the mocked archive.

    Raises
    ------
    urllib.error.HTTPError
        If the URL does not match any mocked download.
    """

    if "github.com/lexibank/beidazihui/archive" in url:
        return _make_zip({
            "beidazihui-master/raw/characters.tsv": _BEIDAZIHUI_CHARACTERS_TSV,
        })
    elif "github.com/osfans/MCPDict/archive" in url:
        return _make_zip({
            "MCPDict-master/": "",
            "MCPDict-master/tools/": "",
            "MCPDict-master/tools/tables/": "",
            "MCPDict-master/tools/tables/output/": "",
            "MCPDict-master/tools/tables/output/_詳情.json": _MCPDICT_DETAIL,
            "MCPDict-master/tools/tables/output/無極.tsv": _MCPDICT_WUJI_TSV,
            "MCPDict-master/tools/tables/output/趙縣.tsv": _MCPDICT_ZHAOXIAN_TSV,
        })
    elif "ccrdata/file/ccr04_guanhua_data_xlsx.zip" in url:
        return _make_zip({
            _CCR_027_FILENAME: _make_xlsx(_CCR_027_ROWS),
        })
    elif "ccrdata/file/ccr05_jinyu_data_xlsx.zip" in url:
        return _make_zip({
            _CCR_072_FILENAME: _make_xlsx(_CCR_072_ROWS),
        })
    else:
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)


def mock_urlopen(url, *args, **kwargs):
    """Fake :func:`urllib.request.urlopen` with in-memory zip payloads.

    The payload of each supported archive URL is built in memory by
    :func:`_get_payload`, so that the download tests do not read any
    local fixture file.
    """

    if isinstance(url, urllib.request.Request):
        url = url.full_url

    return io.BytesIO(_get_payload(url))


def patch():
    """Start the test mocks and return patchers for unpatch.

    A fresh virtual file system is mounted at ``mount_point`` and
    filled with the mock dataset files. The started mocks are, by
    feature:

    - the cache directory environment variables, pointing the caches
      into the virtual file system
    - the network access, faked by mock_urlopen
    - ``open``, ``os.walk``, ``os.mkdir``, ``os.makedirs``,
      ``os.path.isdir/isfile/exists/abspath`` and the equivalent
      ``pathlib.Path`` predicates, routed to the virtual file system
      by the routing functions of :func:`mock_file_system.mount`;
      any other path is handled by the real file system, logging a
      debug message

    File system functions not in the list above are not intercepted
    and operate on the real file system: ``os.listdir``,
    ``os.scandir``, ``os.stat``, ``os.remove``, ``shutil.*``,
    ``Path.glob`` and ``Path.iterdir`` among others. The mounted
    paths deliberately do not exist on the real file system, so a
    leaked access to them fails loudly instead of silently touching
    real files; still, the code under test should stick to the
    intercepted functions.

    The mount point is expected to be absent from the real file
    system; :func:`mock_file_system.mount` logs a warning when it is
    not.

    Returns
    -------
    patchers : list of unittest.mock._patch
        The started patchers, to be passed to unpatch after the tests
        are done.
    """

    file_system = mock_file_system.MockFileSystem()
    routes = mock_file_system.mount(file_system, mount_point)
    # fill a virtual file system with the preset files.
    for path, content in _PRESET_FILES:
        file_system.add_file(path, content)

    patchers = [
        unittest.mock.patch.dict(os.environ, {
            "SINCOMP_CACHE": mock_cache_dir,
        }),
        unittest.mock.patch("urllib.request.urlopen", mock_urlopen),
        unittest.mock.patch("builtins.open", routes.mock_open),
        unittest.mock.patch("os.walk", routes.mock_walk),
        unittest.mock.patch("os.path.isdir", routes.mock_isdir),
        unittest.mock.patch("os.path.isfile", routes.mock_isfile),
        unittest.mock.patch("os.path.exists", routes.mock_exists),
        unittest.mock.patch("os.mkdir", routes.mock_mkdir),
        unittest.mock.patch("os.makedirs", routes.mock_makedirs),
        unittest.mock.patch("os.path.abspath", routes.mock_abspath),
        # pathlib methods bypass os.path and os.stat, route them too,
        # or libraries like pandas checking parent directories via
        # pathlib would fail on mounted paths
        unittest.mock.patch(
            "pathlib.Path.is_dir",
            lambda self, *args, **kwargs: routes.mock_isdir(os.fspath(self)),
        ),
        unittest.mock.patch(
            "pathlib.Path.is_file",
            lambda self, *args, **kwargs: routes.mock_isfile(os.fspath(self)),
        ),
        unittest.mock.patch(
            "pathlib.Path.exists",
            lambda self, *args, **kwargs: routes.mock_exists(os.fspath(self)),
        ),
    ]
    for patcher in patchers:
        patcher.start()

    return patchers


def unpatch(patchers):
    """Stop the test mocks started by patch.

    Callers that reloaded modules to pick up
    the patched environment must reload them again to restore their
    import-time state.

    Parameters
    ----------
    patchers : list of unittest.mock._patch
        The patchers returned by patch.
    """

    for patcher in reversed(patchers):
        patcher.stop()
