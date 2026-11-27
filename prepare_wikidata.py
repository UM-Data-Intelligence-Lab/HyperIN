# ====================================================================
# 开头：import + 全局变量 + 通用工具函数
# ====================================================================
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 必须设置
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
os.environ['HF_HUB_DOWNLOAD_MAX_RETRIES'] = '10'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['HF_HUB_OFFLINE'] = '0'

import json
import random
import os
import hashlib
import pandas as pd
import time
from pathlib import Path
import torch
from curl_cffi import requests
from curl_cffi.curl import CurlError
from sentence_transformers import SentenceTransformer
from hashlib import md5

# ========== 原有全局变量【完全保留，不改动名字】 ==========
PROXY_CONFIG = None
BASE_DELAY = 0.6
JITTER_RANGE = 0.4
BATCH_QUERY_NUM = 50
MAX_RETRY = 3
BASE_BACKOFF = 2
BASE_TIMEOUT = 30
MAX_ALLOW_TIMEOUT = 480
# 隐私信息：真实凭据不入库，从环境变量读取
BAIDU_APPID = os.environ.get("BAIDU_APPID", "")
BAIDU_SECRET_KEY = os.environ.get("BAIDU_SECRET_KEY", "")
session = requests.Session(impersonate="chrome120")

# 语言优先级：英文 → 中文 → 大语种 → 其余小语种随机
PRIORITY_LANG_LIST = ["en", "en-us", "en-gb", "en-ca", "en-au", "en-nz", "simple",
                      "zh", "zh-hans", "zh-hant", "zh-cn", "zh-tw", "zh-hk", "zh-sg",
                      "es", "fr", "de", "ja", "ko", "ru", "pt", "it", "ar",
                      "nl", "pl", "tr", "sv", "da", "fi", "no", "id", "vi", "th",
                      "cs", "hu", "el", "ro", "uk", "he", "hi"]

# sbert 编码模型
SBERT_NAME = "sentence-transformers/all-mpnet-base-v2"
sbert_model = None

# 清洗每批保存数
CLEAN_BATCH_SIZE = 100

dataset_list = ["WD50K", "WD50K33", "WD50K66", "WD50K100", "WIKIPEOPLE"]
# 第一到三步仍按全部数据集维护全局 raw/clean；第四到六步只跑这里指定的数据集
RUN_DATASET_LIST = ["WD50K66"]

# 全局 item 文本目录：raw 是爬取后选语言的紧凑结果，clean 是清洗翻译后的最终结果
WIKI_ITEM_DIRECTORY = Path("wiki_entity_relation")
RAW_ITEM_FILEPATH = WIKI_ITEM_DIRECTORY / "raw.json"
CLEAN_ITEM_FILEPATH = WIKI_ITEM_DIRECTORY / "clean.json"


# 通用：原子写整个 JSON（先写 .tmp 再 replace，避免崩溃写坏）
def atomic_save_json(filepath: Path, data: dict) -> None:
    temp_filepath = filepath.with_suffix(filepath.suffix + ".tmp")
    with open(file=temp_filepath, mode="w", encoding="utf-8") as temp_file:
        json.dump(obj=data, fp=temp_file, ensure_ascii=False, indent=2)
    temp_filepath.replace(filepath)


# 内容未变化时不重写，保证 wiki_entity_relation 下的已爬取文件不被改动
def atomic_save_json_if_changed(filepath: Path, data: dict) -> None:
    if filepath.exists():
        with open(file=filepath, mode="r", encoding="utf-8") as file:
            old_data = json.load(fp=file)
        if old_data == data:
            return
    atomic_save_json(filepath=filepath, data=data)


# ====================================================================
# 第一步：合并所有数据集的 ent 和 rel，去重且 ent/rel 互斥
# ====================================================================
def load_split_df(filepath: Path) -> pd.DataFrame:
    with open(file=filepath, mode="r", encoding="utf-8") as file:
        line_list = [line.strip() for line in file if line.strip()]
    first_line = line_list[0]
    sep = "\t" if "\t" in first_line else ","
    row_list = [row.split(sep) for row in line_list]
    df = pd.DataFrame(data=row_list, dtype=str)
    df = df.apply(func=lambda ds: ds.str.strip())
    return df


def set_columns_name(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    col_list = ["h", "r", "t"]
    max_col_idx = df.shape[1]
    for idx in range(3, max_col_idx, 2):
        pair_idx = (idx - 3) // 2
        col_list.append(f"k{pair_idx}")
        col_list.append(f"v{pair_idx}")
    df.columns = col_list
    return df

def ent_rel_check(ent_list, rel_list):
    for e in ent_list:
        assert e not in rel_list 
    for r in rel_list:
        assert r not in ent_list
        
def collect_ent_rel(data_directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list, list]:
    train_fact = pd.DataFrame()
    valid_fact = pd.DataFrame()
    test_fact = pd.DataFrame()
    split_map = {"train.txt": "train_fact",
                 "valid.txt": "valid_fact",
                 "test.txt": "test_fact"}
    for split_name in split_map.keys():
        filepath = data_directory / split_name
        if not filepath.exists():
            continue
        fact_df = load_split_df(filepath=filepath)
        fact_df = set_columns_name(df=fact_df)
        if split_name == "train.txt":
            train_fact = fact_df
        elif split_name == "valid.txt":
            valid_fact = fact_df
        elif split_name == "test.txt":
            test_fact = fact_df
    temp = pd.concat(objs=[train_fact, valid_fact, test_fact], ignore_index=True)
    full_df = temp
    h_ent_ds = full_df["h"].rename("uid")
    t_ent_ds = full_df["t"].rename("uid")
    v_col_list = [col for col in full_df.columns if col.startswith("v")]
    v_ds = pd.concat(objs=[full_df[col] for col in v_col_list]).dropna().rename("uid")
    temp = pd.concat(objs=[h_ent_ds, t_ent_ds, v_ds])
    temp = temp.drop_duplicates()
    temp = temp.reset_index(drop=True)
    ent_list = temp.tolist()
    r_rel_ds = full_df["r"].rename("uid")
    k_col_list = [col for col in full_df.columns if col.startswith("k")]
    k_ds = pd.concat(objs=[full_df[col] for col in k_col_list]).dropna().rename("uid")
    temp = pd.concat(objs=[r_rel_ds, k_ds])
    temp = temp.drop_duplicates()
    temp = temp.reset_index(drop=True)
    rel_list = temp.tolist()
    ent_rel_check(ent_list=ent_list, rel_list=rel_list)
    return train_fact, valid_fact, test_fact, ent_list, rel_list


def load_dataset_split(data_directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list, list]:
    train_fact, valid_fact, test_fact, ent_list, rel_list = collect_ent_rel(data_directory=data_directory)
    return train_fact, valid_fact, test_fact, ent_list, rel_list



# ========== 第一步：运行代码 ==========
all_ent_set = set()
all_rel_set = set()
for name in dataset_list:
    directory_path = Path(name)
    if not directory_path.is_dir():
        continue
    train_fact, valid_fact, test_fact, ent_list, rel_list = load_dataset_split(data_directory=directory_path)
    all_ent_set.update(ent_list)
    all_rel_set.update(rel_list)
all_ent_list = sorted(all_ent_set)
all_rel_list = sorted(all_rel_set)
# ent rel 检查逻辑不要变
ent_rel_check(ent_list=all_ent_list, rel_list=all_rel_list)
# 全局待处理 uid 列表（恒定不变），第二、三步直接复用，不再重复求值
all_uid_list = all_ent_list + all_rel_list
print(f"合并去重完成：ent {len(all_ent_list)} 个，rel {len(all_rel_list)} 个")


# ====================================================================
# 第二步：统一爬虫结果到 wiki_entity_relation/raw.json，每批即做语言选择
# ====================================================================
def pick_language_text(raw_data: dict, field: str) -> tuple[str, str]:
    lang_map = raw_data.get(field, {})
    for priority_lang in PRIORITY_LANG_LIST:
        lang_value = lang_map.get(priority_lang)
        if lang_value and lang_value.get("value"):
            return lang_value["value"], priority_lang
    remain_lang_list = [lang for lang in lang_map if lang not in PRIORITY_LANG_LIST and lang_map[lang].get("value")]
    if remain_lang_list:
        random_lang = random.choice(remain_lang_list)
        return lang_map[random_lang]["value"], random_lang
    return "", ""


def pick_alias_text(raw_data: dict) -> tuple[str, str]:
    alias_map = raw_data.get("aliases", {})
    for priority_lang in PRIORITY_LANG_LIST:
        alias_list = alias_map.get(priority_lang)
        if alias_list and alias_list[0].get("value"):
            return alias_list[0]["value"], priority_lang
    remain_lang_list = [lang for lang in alias_map if lang not in PRIORITY_LANG_LIST and alias_map[lang] and alias_map[lang][0].get("value")]
    if remain_lang_list:
        random_lang = random.choice(remain_lang_list)
        return alias_map[random_lang][0]["value"], random_lang
    return "", ""


def select_lang_fields(raw_data: dict) -> dict:
    label, label_lang = pick_language_text(raw_data=raw_data, field="labels")
    desc, desc_lang = pick_language_text(raw_data=raw_data, field="descriptions")
    alias, alias_lang = pick_alias_text(raw_data=raw_data)
    selected_data = {"name": label,
                     "name_language": label_lang,
                     "desc": desc,
                     "desc_language": desc_lang,
                     "alias": alias,
                     "alias_language": alias_lang}
    return selected_data


def batch_fetch_ids(uid_list: list) -> tuple[dict, float]:
    start_timestamp = time.time()
    uid_join_str = "|".join(uid_list)
    url = "https://www.wikidata.org/w/api.php"
    params = {"action": "wbgetentities",
              "ids": uid_join_str,
              "format": "json",
              "maxlag": 5}
    retry_count = 0
    current_timeout = BASE_TIMEOUT
    while retry_count < MAX_RETRY:
        proxies = PROXY_CONFIG
        try:
            response = session.get(url=url,
                                   params=params,
                                   proxies=proxies,
                                   timeout=(current_timeout, MAX_ALLOW_TIMEOUT))
            if response.status_code == 404:
                cost_second = round(number=time.time() - start_timestamp, ndigits=2)
                print(f"批量 {uid_list[0]}...{uid_list[-1]} 404，整批跳过，本轮耗时 {cost_second}s")
                return {}, cost_second
            if response.status_code == 429:
                retry_after_second = int(response.headers.get("Retry-After", BASE_BACKOFF ** (retry_count + 1)))
                print(f"批量触发429限流，等待{retry_after_second}s，重试 {retry_count + 1}/{MAX_RETRY}")
                time.sleep(retry_after_second)
                retry_count = retry_count + 1
                continue
            if response.status_code != 200:
                wait_second = BASE_BACKOFF ** (retry_count + 1) + random.uniform(a=0, b=1)
                print(f"批量异常码{response.status_code}，等待{wait_second:.1f}s重试 {retry_count + 1}/{MAX_RETRY}")
                time.sleep(wait_second)
                retry_count = retry_count + 1
                continue
            raw_data = response.json()
            entity_map = raw_data.get("entities", {})
            result_map = {}
            for uid, entity_data in entity_map.items():
                if "-" not in uid:
                    result_map[uid] = select_lang_fields(raw_data=entity_data)
            cost_second = round(number=time.time() - start_timestamp, ndigits=2)
            print(f"批量成功获取 {len(result_map)} 条实体，本轮耗时 {cost_second}s")
            return result_map, cost_second
        except CurlError as exception:
            if exception.code == 28:
                current_timeout = MAX_ALLOW_TIMEOUT if current_timeout > MAX_ALLOW_TIMEOUT else current_timeout
                wait_second = 2 + random.uniform(a=0, b=1)
                print(f"批量超时，连接超时值调整为{current_timeout}s，等待{wait_second:.1f}s重试，重试 {retry_count + 1}/{MAX_RETRY}")
            else:
                wait_second = 2 + random.uniform(a=0, b=1)
                print(f"批量curl异常 {str(exception)}，等待{wait_second:.1f}s重试，重试 {retry_count + 1}/{MAX_RETRY}")
            time.sleep(wait_second)
            retry_count = retry_count + 1
        except Exception as exception:
            wait_second = 2 + random.uniform(a=0, b=1)
            print(f"批量请求异常 {str(exception)}，等待{wait_second:.1f}s重试，重试 {retry_count + 1}/{MAX_RETRY}")
            time.sleep(wait_second)
            retry_count = retry_count + 1
    cost_second = round(number=time.time() - start_timestamp, ndigits=2)
    print(f"批量 {uid_list[0]} 全部重试失败，本轮耗时 {cost_second}s")
    return {}, cost_second


def wiki_crawling(todo_uid_list: list) -> tuple[list, dict, float]:
    # 只爬取，不保存：逐批爬，yield (batch_uid_list, batch_result_map, batch_cost_second)
    for start_idx in range(0, len(todo_uid_list), BATCH_QUERY_NUM):
        batch_uid_list = todo_uid_list[start_idx : start_idx + BATCH_QUERY_NUM]
        batch_result_map, batch_cost_second = batch_fetch_ids(uid_list=batch_uid_list)
        yield batch_uid_list, batch_result_map, batch_cost_second
        sleep_jitter_second = BASE_DELAY + random.uniform(a=0, b=JITTER_RANGE)
        print(f"sleep {sleep_jitter_second}")
        time.sleep(sleep_jitter_second)


# ========== 第二步：运行代码（负责 done/todo 过滤、更新 raw.json、保存） ==========
WIKI_ITEM_DIRECTORY.mkdir(parents=True, exist_ok=True)
item_raw_map = {}
if RAW_ITEM_FILEPATH.exists():
    with open(file=RAW_ITEM_FILEPATH, mode="r", encoding="utf-8") as file:
        item_raw_map = json.load(fp=file)
done_uid_set = set(item_raw_map.keys())
todo_uid_list = [uid for uid in all_uid_list if uid not in done_uid_set]
current_saved_count = len(done_uid_set)
current_remain_count = len(todo_uid_list)
for batch_uid_list, batch_result_map, batch_cost_second in wiki_crawling(todo_uid_list=todo_uid_list):
    get_count = len(batch_result_map)
    current_saved_count = current_saved_count + get_count
    current_remain_count = current_remain_count - len(batch_uid_list)
    print(f"【进度更新】累计已保存：{current_saved_count} | 剩余待爬：{current_remain_count} | 本批耗时：{batch_cost_second}s")
    if batch_result_map:
        item_raw_map.update(batch_result_map)
        atomic_save_json_if_changed(filepath=RAW_ITEM_FILEPATH, data=item_raw_map)
# 收敛：只保留 all_uid_list 内的 uid（去掉 raw.json 里可能残留的多余键），再统一保存一次
item_raw_map = {uid: item_raw_map[uid] for uid in all_uid_list}
atomic_save_json_if_changed(filepath=RAW_ITEM_FILEPATH, data=item_raw_map)
print(f"【爬虫完成】统一写入 {RAW_ITEM_FILEPATH}")


# ====================================================================
# 第三步：清洗所有 item → wiki_entity_relation/clean.json
#   （① 全量补空缺不翻译 → ② 分派需/不需翻译 → ③ 需要翻译部分断点续跑、每 100 个保存）
# ====================================================================
def baidu_translate(q: str, from_lang: str = "auto", to_lang: str = "en"):
    # ========== 替换为你自己的 ==========
    appid = BAIDU_APPID
    appkey = BAIDU_SECRET_KEY
    # ==================================
    endpoint = "http://api.fanyi.baidu.com"
    path = "/api/trans/vip/translate"
    url = endpoint + path
    salt = str(random.randint(32768, 65536))
    # 签名规则：appid + q + salt + appkey，直接拼接后MD5小写
    sign_raw = appid + q + salt + appkey
    sign = md5(sign_raw.encode("utf-8")).hexdigest()
    params = {
        "q": q,
        "from": from_lang,
        "to": to_lang,
        "appid": appid,
        "salt": salt,
        "sign": sign
    }
    retry_count = 0
    current_timeout = BASE_TIMEOUT
    while retry_count < MAX_RETRY:
        try:
            resp = requests.get(url, params=params, timeout=(current_timeout, MAX_ALLOW_TIMEOUT))
            resp.raise_for_status()
            res_json = resp.json()
            if "trans_result" in res_json:
                # 兼容多段返回，拼接全部结果
                out = "\n".join(item["dst"] for item in res_json["trans_result"])
                return out
            else:
                return q
        except CurlError as exception:
            if exception.code == 28:
                # 连接超时：翻倍后重试（封顶 MAX_ALLOW_TIMEOUT）
                current_timeout = min(current_timeout * 2, MAX_ALLOW_TIMEOUT)
                print(f"翻译连接超时，超时值调整为{current_timeout}s，重试 {retry_count + 1}/{MAX_RETRY}")
            else:
                print(f"翻译curl异常 {str(exception)}，重试 {retry_count + 1}/{MAX_RETRY}")
        except Exception as exception:
            print(f"翻译请求异常 {str(exception)}，重试 {retry_count + 1}/{MAX_RETRY}")
        wait_second = BASE_BACKOFF ** (retry_count + 1) + random.uniform(a=0, b=1)
        print(f"等待{wait_second:.1f}s后重试 {retry_count + 1}/{MAX_RETRY}")
        time.sleep(wait_second)
        retry_count = retry_count + 1
    # 全部重试失败：返回原文，不中断流水线
    return q


def translate_text(text: str, lang: str) -> str:
    if 'en' in lang:
        out = text
    else:
        out = baidu_translate(q=text, from_lang='auto', to_lang="en")
    return out


def clean_item_text(uid: str, item_type: str, raw_data: dict) -> dict:
    # 只补空缺，不做翻译（翻译放到第三步②分派后单独做）
    name = raw_data.get("name", "")
    name_language = raw_data.get("name_language", "")
    alias = raw_data.get("alias", "")
    alias_language = raw_data.get("alias_language", "")
    desc = raw_data.get("desc", "")
    desc_language = raw_data.get("desc_language", "")
    if name:
        clean_name, clean_name_lang = name, name_language
    elif alias:
        clean_name, clean_name_lang = alias, alias_language
    else:
        clean_name, clean_name_lang = uid, "en"
    if desc:
        clean_desc, clean_desc_lang = desc, desc_language
    elif name:
        clean_desc, clean_desc_lang = name, name_language
    elif alias:
        clean_desc, clean_desc_lang = alias, alias_language
    else:
        clean_desc, clean_desc_lang = uid, "en"
    item_dict = {"uid": uid,
                 "name": clean_name,
                 "desc": clean_desc,
                 "type": item_type,
                 "name_lang": clean_name_lang,
                 "desc_lang": clean_desc_lang}
    return item_dict


def load_raw_map(filepath: Path) -> dict:
    if not filepath.exists():
        return {}
    with open(file=filepath, mode="r", encoding="utf-8") as file:
        item_raw_map = json.load(fp=file)
    return item_raw_map


# ========== 第三步：运行代码（补空缺 → 分派 → 分批翻译落盘） ==========
item_raw_map = load_raw_map(filepath=RAW_ITEM_FILEPATH)
assert len(item_raw_map.keys()) == len(all_uid_list)

# ① 先补空缺（不翻译）：全量生成 item_clean_tmp
item_clean_tmp = {}
for uid in all_uid_list:
    item_type = "ent" if uid in all_ent_set else "rel"
    item_clean_tmp[uid] = clean_item_text(uid=uid, item_type=item_type, raw_data=item_raw_map[uid])

# ② 分派：不需翻译（name/desc 语言均含 en）直接采用并覆盖旧值；需要翻译的进 todo
item_clean_map = {}
if CLEAN_ITEM_FILEPATH.exists():
    with open(file=CLEAN_ITEM_FILEPATH, mode="r", encoding="utf-8") as file:
        item_clean_map = json.load(fp=file)
translate_todo_list = []
for uid in all_uid_list:
    tmp_data = item_clean_tmp[uid]
    if 'en' in tmp_data["name_lang"] and 'en' in tmp_data["desc_lang"]:
        item_clean_map[uid] = tmp_data
    else:
        if not (uid in item_clean_map and 'en' in item_clean_map[uid]["name_lang"] and 'en' in item_clean_map[uid]["desc_lang"]):
            translate_todo_list.append(uid)

# ③ 需要翻译的部分：断点续跑 + 每 100 个保存
if translate_todo_list:
    for start_idx in range(0, len(translate_todo_list), CLEAN_BATCH_SIZE):
        batch_uid_list = translate_todo_list[start_idx : start_idx + CLEAN_BATCH_SIZE]
        for cnt, uid in enumerate(batch_uid_list):
            tmp_data = item_clean_tmp[uid]
            tmp_data["name"] = translate_text(text=tmp_data["name"], lang=tmp_data["name_lang"])
            tmp_data["desc"] = translate_text(text=tmp_data["desc"], lang=tmp_data["desc_lang"])
            tmp_data["name_lang"] = "en"
            tmp_data["desc_lang"] = "en"
            print(f"【进度】{cnt} | {tmp_data}")
            item_clean_map[uid] = tmp_data
        remain_count = len(translate_todo_list) - (start_idx + len(batch_uid_list))
        print(f"【翻译进度】累计已保存：{len(item_clean_map)} | 剩余待翻译：{remain_count}")
        # 统一原子保存
        atomic_save_json_if_changed(filepath=CLEAN_ITEM_FILEPATH, data=item_clean_map)
    print(f"【第三步完成】清洗+翻译 {len(item_clean_map)} 个 item，写入 {CLEAN_ITEM_FILEPATH}")
else:
    # 无需新翻译，但第②步可能用 tmp 覆盖了旧值，仍需落盘一次
    atomic_save_json_if_changed(filepath=CLEAN_ITEM_FILEPATH, data=item_clean_map)
    print(f"【第三步完成】无需新翻译，保存 {len(item_clean_map)} 个 item，写入 {CLEAN_ITEM_FILEPATH}")
# 收敛：只保留 all_uid_list 内的 uid，再保存一次，保证与 raw.json 的键完全对齐
item_clean_map = {uid: item_clean_map[uid] for uid in all_uid_list}
atomic_save_json_if_changed(filepath=CLEAN_ITEM_FILEPATH, data=item_clean_map)
assert len(item_clean_map.keys()) == len(item_raw_map.keys())


# ====================================================================
# 第四步：逐个数据集做 ent/rel 的 sbert 编码 -> ent_emb.pth rel_emb.pth
# ====================================================================
EMB_CHUNK_SIZE = 20000
EMB_BATCH_SIZE = 128
# cache 目录只放断点续跑标记，不放正式产物
CACHE_DIRECTORY_NAME = "cache"


# 索引阶段：raw/clean 里用 uid 兜底的条目视为无有效文本，统一输出为空
def normalize_item_text(uid: str, text: str) -> str:
    return "" if text == uid else text


# 编码阶段：item 的编码文本为 "name: desc"，名称单独缺失时退回描述，描述缺失时退回名称
# 注意：改动这里的拼接方式后，必须删除已有的 ent_emb.pth / rel_emb.pth，否则第四步会按行数与时间戳误判为可复用
def build_item_emb_text(uid: str, clean_data: dict) -> str:
    name = normalize_item_text(uid=uid, text=clean_data["name"])
    desc = normalize_item_text(uid=uid, text=clean_data["desc"])
    if name and desc:
        text = f"{name}: {desc}"
    elif name:
        text = name
    else:
        text = desc
    return text


# 编码阶段：分块编码并搬到 CPU，避免整份向量常驻显存
def encode_desc_list(desc_list: list[str], sbert_model: SentenceTransformer) -> torch.Tensor:
    emb_chunk_list = []
    for start_idx in range(0, len(desc_list), EMB_CHUNK_SIZE):
        desc_chunk = desc_list[start_idx : start_idx + EMB_CHUNK_SIZE]
        emb_chunk = sbert_model.encode(desc_chunk, batch_size=EMB_BATCH_SIZE, convert_to_tensor=True)
        emb_chunk_list.append(emb_chunk.detach().cpu())
    emb = torch.cat(tensors=emb_chunk_list, dim=0)
    return emb


# 校验阶段：输出文件必须比原始 txt 新，才视为有效缓存
def collect_source_mtime(data_directory: Path) -> float:
    source_mtime_list = []
    for split_name in ("train", "valid", "test"):
        filepath = data_directory / f"{split_name}.txt"
        if filepath.exists():
            source_mtime_list.append(filepath.stat().st_mtime)
    return max(source_mtime_list) if source_mtime_list else 0.0


def file_is_fresh(filepath: Path, source_mtime: float) -> bool:
    return filepath.exists() and filepath.stat().st_mtime >= source_mtime


# 校验阶段：嵌入文件必须是 {bert_name: tensor}，行数匹配、比源数据新且全部为有限值
def emb_file_is_valid(filepath: Path, expected_count: int, source_mtime: float) -> bool:
    if not file_is_fresh(filepath=filepath, source_mtime=source_mtime):
        return False
    try:
        emb_dict = torch.load(filepath, map_location="cpu", weights_only=False)
    except Exception:
        return False
    emb = emb_dict.get(SBERT_NAME)
    if emb is None:
        return False
    if emb.dim() != 2 or emb.shape[0] != expected_count:
        return False
    if not torch.isfinite(emb).all():
        return False
    return True


# ========== 第四步：运行代码 ==========
for name in RUN_DATASET_LIST:
    directory_path = Path(name)
    if not directory_path.is_dir():
        continue
    _, _, _, now_dataset_ent_list, now_dataset_rel_list = load_dataset_split(data_directory=directory_path)
    source_mtime = collect_source_mtime(data_directory=directory_path)
    ent_savepath = directory_path / "ent_emb.pth"
    rel_savepath = directory_path / "rel_emb.pth"
    ent_valid = emb_file_is_valid(filepath=ent_savepath, expected_count=len(now_dataset_ent_list), source_mtime=source_mtime)
    rel_valid = emb_file_is_valid(filepath=rel_savepath, expected_count=len(now_dataset_rel_list), source_mtime=source_mtime)
    if ent_valid and rel_valid:
        print(f"【第四步跳过】{name} ent_emb / rel_emb 已存在且完整")
        continue
    if sbert_model is None:
        sbert_model = SentenceTransformer(SBERT_NAME)
    if not ent_valid:
        text_list = [build_item_emb_text(uid=uid, clean_data=item_clean_map[uid]) for uid in now_dataset_ent_list]
        ent_emb = encode_desc_list(desc_list=text_list, sbert_model=sbert_model)
        torch.save({SBERT_NAME: ent_emb}, ent_savepath)
        print(f"【第四步完成】{name} ent {len(now_dataset_ent_list)} 个，写入 {ent_savepath}")
    if not rel_valid:
        text_list = [build_item_emb_text(uid=uid, clean_data=item_clean_map[uid]) for uid in now_dataset_rel_list]
        rel_emb = encode_desc_list(desc_list=text_list, sbert_model=sbert_model)
        torch.save({SBERT_NAME: rel_emb}, rel_savepath)
        print(f"【第四步完成】{name} rel {len(now_dataset_rel_list)} 个，写入 {rel_savepath}")


# ====================================================================
# 第五步：构造 fact/pred jsonl（索引、泄漏清洗、邻居、预测样本）
# ====================================================================
BLANK_IDX = -100
NEIGHBOR_HOP_KEY = "1_hop"
NEIGHBOR_FACT_MAX_COUNT = 100
SPLIT_NAME_LIST = ["train", "valid", "test"]
PRED_POSITION_LIST = [("h", "head"), ("r", "relation"), ("t", "tail")]
BUILD_SIGNATURE = {"neighbor_fact_max_count": NEIGHBOR_FACT_MAX_COUNT,
                   "fact_idx_scheme": "global"}


# 读取阶段：一行一个超关系事实，tab 或逗号分隔
def load_split_fact_list(data_directory: Path, split_name: str) -> list[list[str]]:
    filepath = data_directory / f"{split_name}.txt"
    if not filepath.exists():
        return []
    fact_part_list = []
    with open(file=filepath, mode="r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            split_char = "\t" if "\t" in line else ","
            part_list = [part.strip() for part in line.split(split_char)]
            assert len(part_list) >= 3 and len(part_list) % 2 == 1, f"非法事实行：{filepath} | {line}"
            fact_part_list.append(part_list)
    return fact_part_list


# 规范化阶段：h/r/t 与 qualifier 对都保持原始顺序，保证 qualifier_i 的语义位置不变
def build_fact_tuple(part_list: list[str]) -> tuple[str, str, str, tuple[tuple[str, str], ...]]:
    kv_pair_list = []
    for part_idx in range(3, len(part_list), 2):
        kv_pair_list.append((part_list[part_idx], part_list[part_idx + 1]))
    return (part_list[0], part_list[1], part_list[2], tuple(kv_pair_list))


# 判重阶段：保留首次出现顺序，去掉完全相同的超关系事实
def dedup_fact_list(fact_list: list) -> list:
    seen_fact_set = set()
    unique_fact_list = []
    for fact in fact_list:
        if fact in seen_fact_set:
            continue
        seen_fact_set.add(fact)
        unique_fact_list.append(fact)
    return unique_fact_list


# 泄漏检查阶段：valid 去掉 train 事实，test 去掉 train 与 valid 事实
def clean_split_leak(train_fact_list: list, valid_fact_list: list, test_fact_list: list) -> tuple[list, list, list]:
    train_fact_list = dedup_fact_list(fact_list=train_fact_list)
    train_fact_set = set(train_fact_list)
    valid_fact_list = dedup_fact_list(fact_list=[fact for fact in valid_fact_list if fact not in train_fact_set])
    valid_fact_set = set(valid_fact_list)
    test_fact_list = dedup_fact_list(fact_list=[fact for fact in test_fact_list if fact not in train_fact_set and fact not in valid_fact_set])
    return train_fact_list, valid_fact_list, test_fact_list


# 索引阶段：复刻 collect_ent_rel 的首次出现顺序
# 顺序为 h 列 -> t 列 -> 各 qe 列；r 列 -> 各 qr 列
def collect_ent_rel_uid(fact_list: list) -> tuple[list[str], list[str]]:
    ent_uid_list = []
    ent_uid_set = set()
    for fact in fact_list:
        if fact[0] not in ent_uid_set:
            ent_uid_set.add(fact[0])
            ent_uid_list.append(fact[0])
    for fact in fact_list:
        if fact[2] not in ent_uid_set:
            ent_uid_set.add(fact[2])
            ent_uid_list.append(fact[2])
    max_kv_count = max((len(fact[3]) for fact in fact_list), default=0)
    for kv_idx in range(max_kv_count):
        for fact in fact_list:
            if kv_idx >= len(fact[3]):
                continue
            v_uid = fact[3][kv_idx][1]
            if v_uid not in ent_uid_set:
                ent_uid_set.add(v_uid)
                ent_uid_list.append(v_uid)
    rel_uid_list = []
    rel_uid_set = set()
    for fact in fact_list:
        rel_uid = fact[1]
        if rel_uid not in rel_uid_set:
            rel_uid_set.add(rel_uid)
            rel_uid_list.append(rel_uid)
    for kv_idx in range(max_kv_count):
        for fact in fact_list:
            if kv_idx >= len(fact[3]):
                continue
            k_uid = fact[3][kv_idx][0]
            if k_uid not in rel_uid_set:
                rel_uid_set.add(k_uid)
                rel_uid_list.append(k_uid)
    return ent_uid_list, rel_uid_list


# 索引阶段：ent idx 在 [0, num_ent-1]，rel idx 在 [num_ent, num_ent+num_rel-1]
def build_item_info_map(item_clean_map: dict, ent_uid_list: list[str], rel_uid_list: list[str]) -> dict:
    item_info_map = {}
    for ent_idx, ent_uid in enumerate(ent_uid_list):
        clean_data = item_clean_map[ent_uid]
        item_info_map[ent_uid] = {"uid": ent_uid,
                                  "idx": ent_idx,
                                  "name": normalize_item_text(uid=ent_uid, text=clean_data["name"]),
                                  "desc": normalize_item_text(uid=ent_uid, text=clean_data["desc"]),
                                  "type": "ent"}
    ent_count = len(ent_uid_list)
    for rel_offset, rel_uid in enumerate(rel_uid_list):
        clean_data = item_clean_map[rel_uid]
        item_info_map[rel_uid] = {"uid": rel_uid,
                                  "idx": ent_count + rel_offset,
                                  "name": normalize_item_text(uid=rel_uid, text=clean_data["name"]),
                                  "desc": normalize_item_text(uid=rel_uid, text=clean_data["desc"]),
                                  "type": "rel"}
    return item_info_map


# 写出阶段：jsonl 每行一个对象，不写缩进以控制体积
def write_jsonl(filepath: Path, record_list: list) -> None:
    with open(file=filepath, mode="w", encoding="utf-8") as file:
        for record in record_list:
            file.write(json.dumps(obj=record, ensure_ascii=False, separators=(",", ":")) + "\n")


# 规范化事实：只写 idx，uid/name/desc 全部由 entity.jsonl 与 relation.jsonl 解析
def build_fact_record(fact_idx: int, fact: tuple, item_info_map: dict) -> dict:
    head_uid, rel_uid, tail_uid, kv_pair_tuple = fact
    triple = {"idx": [item_info_map[head_uid]["idx"], item_info_map[rel_uid]["idx"], item_info_map[tail_uid]["idx"]]}
    kv_idx_list = []
    for k_uid, v_uid in kv_pair_tuple:
        kv_idx_list.append([item_info_map[k_uid]["idx"], item_info_map[v_uid]["idx"]])
    qualifiers = {"idx": kv_idx_list}
    fact_record = {"fact_idx": fact_idx, "triple": triple, "qualifiers": qualifiers}
    return fact_record


# 预测样本：只写 idx，按预测位置把对应 idx 替换为 -100，answer 保留原 idx
def build_pred_record(fact_idx: int,
                      sample_idx: int,
                      neighbor_fact_idx_list: list,
                      fact: tuple,
                      item_info_map: dict,
                      pred_type: str,
                      blank_role: str,
                      blank_kv_idx: int) -> dict:
    head_uid, rel_uid, tail_uid, kv_pair_tuple = fact
    triple_idx_list = [item_info_map[head_uid]["idx"], item_info_map[rel_uid]["idx"], item_info_map[tail_uid]["idx"]]
    answer_idx = 0
    if blank_role == "head":
        answer_idx = triple_idx_list[0]
        triple_idx_list[0] = BLANK_IDX
    elif blank_role == "relation":
        answer_idx = triple_idx_list[1]
        triple_idx_list[1] = BLANK_IDX
    elif blank_role == "tail":
        answer_idx = triple_idx_list[2]
        triple_idx_list[2] = BLANK_IDX
    triple = {"idx": triple_idx_list}
    kv_idx_list = []
    for kv_idx, (k_uid, v_uid) in enumerate(kv_pair_tuple):
        kv_idx_pair = [item_info_map[k_uid]["idx"], item_info_map[v_uid]["idx"]]
        if kv_idx == blank_kv_idx and blank_role == "k":
            answer_idx = kv_idx_pair[0]
            kv_idx_pair[0] = BLANK_IDX
        if kv_idx == blank_kv_idx and blank_role == "v":
            answer_idx = kv_idx_pair[1]
            kv_idx_pair[1] = BLANK_IDX
        kv_idx_list.append(kv_idx_pair)
    qualifiers = {"idx": kv_idx_list}
    pred_record = {"fact_idx": fact_idx,
                   "sample_idx": sample_idx,
                   "neighbor_fact_idx": {NEIGHBOR_HOP_KEY: neighbor_fact_idx_list},
                   "pred_type": pred_type,
                   "triple": triple,
                   "qualifiers": qualifiers,
                   "answer": {"idx": answer_idx}}
    return pred_record


# 邻居阶段：事实包含的实体为 h、t 与全部 qe，关系不参与邻居匹配
def collect_fact_ent_set(fact: tuple) -> set:
    ent_uid_set = {fact[0], fact[2]}
    for _, v_uid in fact[3]:
        ent_uid_set.add(v_uid)
    return ent_uid_set


# 邻居阶段：实体 -> 训练事实倒排表
def build_ent_fact_idx_map(train_fact_list: list) -> dict:
    ent_fact_idx_map = {}
    for fact_idx, fact in enumerate(train_fact_list):
        for ent_uid in collect_fact_ent_set(fact=fact):
            ent_fact_idx_map.setdefault(ent_uid, []).append(fact_idx)
    return ent_fact_idx_map


# 邻居阶段：统计实体重合数量，按重合数降序、fact idx 升序取前 NEIGHBOR_FACT_MAX_COUNT 条
def collect_neighbor_fact_idx(fact: tuple, fact_idx: int, ent_fact_idx_map: dict, exclude_self: bool) -> list[int]:
    overlap_count_map = {}
    for ent_uid in collect_fact_ent_set(fact=fact):
        for neighbor_fact_idx in ent_fact_idx_map.get(ent_uid, []):
            if exclude_self and neighbor_fact_idx == fact_idx:
                continue
            overlap_count_map[neighbor_fact_idx] = overlap_count_map.get(neighbor_fact_idx, 0) + 1
    sorted_pair_list = sorted(overlap_count_map.items(), key=lambda pair: (-pair[1], pair[0]))
    sorted_pair_list = sorted_pair_list[:NEIGHBOR_FACT_MAX_COUNT]
    neighbor_fact_idx_list = [pair[0] for pair in sorted_pair_list]
    return neighbor_fact_idx_list


# 索引阶段：从完整 pred 记录提取模型需要的字段
def build_pred_index_record(pred_record: dict, sample_idx: int) -> dict:
    pred_index_record = {"sample_idx": sample_idx,
                         "fact_idx": pred_record["fact_idx"],
                         "triple_idx": pred_record["triple"]["idx"],
                         "kv_idx": pred_record["qualifiers"]["idx"],
                         "answer_idx": pred_record["answer"]["idx"]}
    return pred_index_record


# 写出阶段：同一个 split 的邻居只算一次，pred 文件放入 split 目录，并写 {split}_pred.json 索引
def write_split_pred_file(data_directory: Path,
                          split_name: str,
                          fact_list: list,
                          ent_fact_idx_map: dict,
                          item_info_map: dict,
                          fact_idx_offset: int) -> None:
    max_kv_count = max((len(fact[3]) for fact in fact_list), default=0)
    split_directory = data_directory / split_name
    split_directory.mkdir(parents=True, exist_ok=True)
    index_filepath = data_directory / f"{split_name}_pred.json"
    # 清理旧布局 {split}_pred_*.jsonl 和 split 目录内旧文件
    for old_filepath in data_directory.glob(f"{split_name}_pred_*.jsonl"):
        old_filepath.unlink()
    for old_filepath in split_directory.glob("*.jsonl"):
        old_filepath.unlink()
    if index_filepath.exists():
        index_filepath.unlink()

    file_handle_map = {}
    pred_index_map = {}
    try:
        for pred_type, blank_role in PRED_POSITION_LIST:
            filename = f"pred_{pred_type}.jsonl"
            filepath = split_directory / filename
            file_handle_map[(pred_type, blank_role, -1)] = open(file=filepath, mode="w", encoding="utf-8")
            pred_index_map[pred_type] = {}
        for kv_idx in range(max_kv_count):
            for blank_role in ("k", "v"):
                pred_type = f"{blank_role}{kv_idx + 1}"
                filename = f"pred_{pred_type}.jsonl"
                filepath = split_directory / filename
                file_handle_map[(pred_type, blank_role, kv_idx)] = open(file=filepath, mode="w", encoding="utf-8")
                pred_index_map[pred_type] = {}

        sample_idx = 0
        for local_fact_idx, fact in enumerate(fact_list):
            fact_idx = fact_idx_offset + local_fact_idx
            neighbor_fact_idx_list = collect_neighbor_fact_idx(fact=fact,
                                                               fact_idx=fact_idx,
                                                               ent_fact_idx_map=ent_fact_idx_map,
                                                               exclude_self=split_name == "train")
            for pred_type, blank_role in PRED_POSITION_LIST:
                pred_record = build_pred_record(fact_idx=fact_idx,
                                                sample_idx=sample_idx,
                                                neighbor_fact_idx_list=neighbor_fact_idx_list,
                                                fact=fact,
                                                item_info_map=item_info_map,
                                                pred_type=pred_type,
                                                blank_role=blank_role,
                                                blank_kv_idx=-1)
                file_handle = file_handle_map[(pred_type, blank_role, -1)]
                file_handle.write(json.dumps(obj=pred_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                pred_index_map[pred_type][sample_idx] = build_pred_index_record(pred_record=pred_record, sample_idx=sample_idx)
                sample_idx = sample_idx + 1
            for kv_idx in range(len(fact[3])):
                for blank_role in ("k", "v"):
                    pred_type = f"{blank_role}{kv_idx + 1}"
                    pred_record = build_pred_record(fact_idx=fact_idx,
                                                    sample_idx=sample_idx,
                                                    neighbor_fact_idx_list=neighbor_fact_idx_list,
                                                    fact=fact,
                                                    item_info_map=item_info_map,
                                                    pred_type=pred_type,
                                                    blank_role=blank_role,
                                                    blank_kv_idx=kv_idx)
                    file_handle = file_handle_map[(pred_type, blank_role, kv_idx)]
                    file_handle.write(json.dumps(obj=pred_record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    pred_index_map[pred_type][sample_idx] = build_pred_index_record(pred_record=pred_record, sample_idx=sample_idx)
                    sample_idx = sample_idx + 1
    finally:
        for file_handle in file_handle_map.values():
            file_handle.close()
    atomic_save_json(filepath=index_filepath, data=pred_index_map)


# 校验阶段：统计 jsonl 中非空行数
def count_jsonl_record(filepath: Path) -> int:
    if not filepath.exists():
        return -1
    record_count = 0
    with open(file=filepath, mode="r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record_count = record_count + 1
    return record_count


# 校验阶段：第 i 个 qualifier 位应写入“至少 i 对 qualifier”的事实数
def collect_kv_count_list(fact_list: list) -> list[int]:
    max_kv_count = max((len(fact[3]) for fact in fact_list), default=0)
    kv_count_list = []
    for kv_idx in range(max_kv_count):
        kv_count_list.append(sum(1 for fact in fact_list if len(fact[3]) > kv_idx))
    return kv_count_list


# 校验阶段：fact 与 split 目录内 pred 文件行数都匹配、索引结构正确且比源数据新
def split_output_is_valid(data_directory: Path, split_name: str, fact_count: int, kv_count_list: list[int], source_mtime: float) -> bool:
    index_filepath = data_directory / f"{split_name}_pred.json"
    split_directory = data_directory / split_name
    fact_filepath = data_directory / f"{split_name}_fact.jsonl"
    if not file_is_fresh(filepath=index_filepath, source_mtime=source_mtime):
        return False
    if not split_directory.is_dir():
        return False
    if not file_is_fresh(filepath=fact_filepath, source_mtime=source_mtime):
        return False
    with open(file=index_filepath, mode="r", encoding="utf-8") as file:
        pred_index_map = json.load(fp=file)

    expected_type_set = {pred_type for pred_type, blank_role in PRED_POSITION_LIST}
    for kv_idx in range(len(kv_count_list)):
        expected_type_set.add(f"k{kv_idx + 1}")
        expected_type_set.add(f"v{kv_idx + 1}")
    if set(pred_index_map.keys()) != expected_type_set:
        return False

    expected_filename_set = {f"pred_{pred_type}.jsonl" for pred_type in expected_type_set}
    actual_filename_set = {filepath.name for filepath in split_directory.glob("*.jsonl")}
    if actual_filename_set != expected_filename_set:
        return False
    for filename in expected_filename_set:
        if not file_is_fresh(filepath=split_directory / filename, source_mtime=source_mtime):
            return False

    if count_jsonl_record(filepath=fact_filepath) != fact_count:
        return False
    for pred_type, sample_map in pred_index_map.items():
        if not isinstance(sample_map, dict):
            return False
        if pred_type in ("h", "r", "t"):
            expected_count = fact_count
        else:
            expected_count = kv_count_list[int(pred_type[1:]) - 1]
        if len(sample_map) != expected_count:
            return False
        for sample_idx_key, pred_index_record in sample_map.items():
            if int(sample_idx_key) != pred_index_record["sample_idx"]:
                return False
        filename = f"pred_{pred_type}.jsonl"
        if count_jsonl_record(filepath=split_directory / filename) != expected_count:
            return False
    return True


# 数据集阶段：读取原始 split，规范化并完成 train/valid/test 泄漏清洗
def load_clean_split_fact(data_directory: Path) -> tuple[dict, dict, list]:
    raw_fact_map = {}
    for split_name in SPLIT_NAME_LIST:
        part_list_list = load_split_fact_list(data_directory=data_directory, split_name=split_name)
        raw_fact_map[split_name] = [build_fact_tuple(part_list=part_list) for part_list in part_list_list]
    raw_fact_list = raw_fact_map["train"] + raw_fact_map["valid"] + raw_fact_map["test"]
    train_fact_list, valid_fact_list, test_fact_list = clean_split_leak(train_fact_list=raw_fact_map["train"],
                                                                        valid_fact_list=raw_fact_map["valid"],
                                                                        test_fact_list=raw_fact_map["test"])
    cleaned_fact_map = {"train": train_fact_list, "valid": valid_fact_list, "test": test_fact_list}
    return cleaned_fact_map, raw_fact_map, raw_fact_list


# 数据集阶段：一个数据集内完成索引、判重、fact jsonl、pred jsonl
def build_dataset_output(dataset_name: str,
                         data_directory: Path,
                         item_clean_map: dict,
                         output_directory: Path | None = None) -> None:
    output_directory = data_directory if output_directory is None else output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    cleaned_fact_map, raw_fact_map, raw_fact_list = load_clean_split_fact(data_directory=data_directory)
    ent_uid_list, rel_uid_list = collect_ent_rel_uid(fact_list=raw_fact_list)
    item_info_map = build_item_info_map(item_clean_map=item_clean_map, ent_uid_list=ent_uid_list, rel_uid_list=rel_uid_list)
    source_mtime = collect_source_mtime(data_directory=data_directory)
    cache_directory = output_directory / CACHE_DIRECTORY_NAME
    cache_directory.mkdir(parents=True, exist_ok=True)
    signature_filepath = cache_directory / "build_signature.json"
    signature_is_valid = False
    if signature_filepath.exists():
        with open(file=signature_filepath, mode="r", encoding="utf-8") as file:
            saved_signature = json.load(fp=file)
        signature_is_valid = saved_signature == BUILD_SIGNATURE
    ent_filepath = output_directory / "entity.jsonl"
    rel_filepath = output_directory / "relation.jsonl"
    mapping_is_valid = (file_is_fresh(filepath=ent_filepath, source_mtime=source_mtime) and
                        file_is_fresh(filepath=rel_filepath, source_mtime=source_mtime) and
                        count_jsonl_record(filepath=ent_filepath) == len(ent_uid_list) and
                        count_jsonl_record(filepath=rel_filepath) == len(rel_uid_list))
    if mapping_is_valid:
        print(f"【第五步跳过】{dataset_name} entity / relation 已存在且完整")
    else:
        ent_record_list = []
        for ent_uid in ent_uid_list:
            ent_info = item_info_map[ent_uid]
            ent_record_list.append({"ent_idx": ent_info["idx"],
                                    "ent_uid": ent_uid,
                                    "ent_name": ent_info["name"],
                                    "ent_desc": ent_info["desc"]})
        rel_record_list = []
        for rel_uid in rel_uid_list:
            rel_info = item_info_map[rel_uid]
            rel_record_list.append({"rel_idx": rel_info["idx"],
                                    "rel_uid": rel_uid,
                                    "rel_name": rel_info["name"],
                                    "rel_desc": rel_info["desc"]})
        write_jsonl(filepath=ent_filepath, record_list=ent_record_list)
        write_jsonl(filepath=rel_filepath, record_list=rel_record_list)
    # fact_idx 跨 split 连续：train [0, Ntrain-1]，valid [Ntrain, Ntrain+Nvalid-1]，test 依次后移
    fact_idx_offset_map = {}
    fact_idx_range_map = {}
    fact_idx_offset = 0
    for split_name in SPLIT_NAME_LIST:
        fact_idx_offset_map[split_name] = fact_idx_offset
        split_fact_count = len(cleaned_fact_map[split_name])
        fact_idx_range_map[split_name] = [fact_idx_offset, fact_idx_offset + split_fact_count - 1] if split_fact_count else []
        fact_idx_offset = fact_idx_offset + split_fact_count
    rebuild_split_list = []
    for split_name in SPLIT_NAME_LIST:
        if not signature_is_valid:
            rebuild_split_list.append(split_name)
            continue
        fact_list = cleaned_fact_map[split_name]
        kv_count_list = collect_kv_count_list(fact_list=fact_list)
        if not split_output_is_valid(data_directory=output_directory,
                                     split_name=split_name,
                                     fact_count=len(fact_list),
                                     kv_count_list=kv_count_list,
                                     source_mtime=source_mtime):
            rebuild_split_list.append(split_name)
    if rebuild_split_list:
        ent_fact_idx_map = build_ent_fact_idx_map(train_fact_list=cleaned_fact_map["train"])
        for split_name in rebuild_split_list:
            fact_record_list = []
            for local_fact_idx, fact in enumerate(cleaned_fact_map[split_name]):
                fact_idx = fact_idx_offset_map[split_name] + local_fact_idx
                fact_record_list.append(build_fact_record(fact_idx=fact_idx, fact=fact, item_info_map=item_info_map))
            write_jsonl(filepath=output_directory / f"{split_name}_fact.jsonl", record_list=fact_record_list)
            write_split_pred_file(data_directory=output_directory,
                                  split_name=split_name,
                                  fact_list=cleaned_fact_map[split_name],
                                  ent_fact_idx_map=ent_fact_idx_map,
                                  item_info_map=item_info_map,
                                  fact_idx_offset=fact_idx_offset_map[split_name])
    if not signature_is_valid:
        atomic_save_json(filepath=signature_filepath, data=BUILD_SIGNATURE)
    raw_count_list = [len(raw_fact_map[split_name]) for split_name in SPLIT_NAME_LIST]
    clean_count_list = [len(cleaned_fact_map[split_name]) for split_name in SPLIT_NAME_LIST]
    print(f"【数据集完成】{dataset_name} ent {len(ent_uid_list)} | rel {len(rel_uid_list)} | "
          f"train/valid/test 原始 {raw_count_list} -> 清洗后 {clean_count_list} | "
          f"邻居上限 {NEIGHBOR_FACT_MAX_COUNT} | fact idx 范围 {fact_idx_range_map} | 重建 split {rebuild_split_list}")


# 批量阶段：遍历 WD 系列与 WIKIPEOPLE
def build_all_dataset(data_root: Path, item_clean_map: dict, dataset_name_list: list | None = None, output_directory: Path | None = None) -> None:
    dataset_name_list = dataset_list if dataset_name_list is None else dataset_name_list
    for name in dataset_name_list:
        directory_path = data_root / name
        if not directory_path.is_dir():
            print(f"【跳过】{directory_path} 不存在")
            continue
        dataset_output_directory = directory_path if output_directory is None else output_directory / name
        build_dataset_output(dataset_name=name,
                             data_directory=directory_path,
                             item_clean_map=item_clean_map,
                             output_directory=dataset_output_directory)


# ========== 第五步：运行代码（与前面步骤一致，需要在 dataset/ 目录下运行） ==========
build_all_dataset(data_root=Path("."), item_clean_map=item_clean_map, dataset_name_list=RUN_DATASET_LIST)


# ====================================================================
# 第六步：只对训练集完整事实做 mpnet 编码 -> fact_emb.pth
# valid/test 只作为查询，不进入邻居 MPNN，因此不生成 fact emb
# ====================================================================
# 编码阶段：事实文本按 h, r, t, qr1, qe1, qr2, qe2, ... 顺序拼接
def build_fact_desc(fact: tuple, item_info_map: dict) -> str:
    head_uid, rel_uid, tail_uid, kv_pair_tuple = fact
    name_part_list = [item_info_map[head_uid]["name"], item_info_map[rel_uid]["name"], item_info_map[tail_uid]["name"]]
    for k_uid, v_uid in kv_pair_tuple:
        name_part_list.append(item_info_map[k_uid]["name"])
        name_part_list.append(item_info_map[v_uid]["name"])
    return ", ".join(name_part_list)


# 编码阶段：训练事实按 fact_idx 顺序编码，第 i 行对应 train_fact.jsonl 的第 i 条
def build_train_fact_emb(dataset_name: str,
                         data_directory: Path,
                         item_clean_map: dict,
                         sbert_model: SentenceTransformer) -> torch.Tensor:
    cleaned_fact_map, _, raw_fact_list = load_clean_split_fact(data_directory=data_directory)
    train_fact_list = cleaned_fact_map["train"]
    assert train_fact_list, f"{dataset_name} 训练集为空"
    ent_uid_list, rel_uid_list = collect_ent_rel_uid(fact_list=raw_fact_list)
    item_info_map = build_item_info_map(item_clean_map=item_clean_map, ent_uid_list=ent_uid_list, rel_uid_list=rel_uid_list)
    desc_list = [build_fact_desc(fact=fact, item_info_map=item_info_map) for fact in train_fact_list]
    fact_emb = encode_desc_list(desc_list=desc_list, sbert_model=sbert_model)
    return fact_emb


# ========== 第六步：运行代码 ==========
for name in RUN_DATASET_LIST:
    directory_path = Path(name)
    if not directory_path.is_dir():
        continue
    train_fact_filepath = directory_path / "train_fact.jsonl"
    expected_fact_count = count_jsonl_record(filepath=train_fact_filepath)
    source_mtime = train_fact_filepath.stat().st_mtime if train_fact_filepath.exists() else 0.0
    save_filepath = directory_path / "fact_emb.pth"
    if expected_fact_count >= 0 and emb_file_is_valid(filepath=save_filepath, expected_count=expected_fact_count, source_mtime=source_mtime):
        print(f"【第六步跳过】{name} fact_emb 已存在且完整")
        continue
    if sbert_model is None:
        sbert_model = SentenceTransformer(SBERT_NAME)
    fact_emb = build_train_fact_emb(dataset_name=name,
                                    data_directory=directory_path,
                                    item_clean_map=item_clean_map,
                                    sbert_model=sbert_model)
    fact_emb_info = {SBERT_NAME: fact_emb}
    torch.save(fact_emb_info, save_filepath)
    print(f"【第六步完成】{name} 写入 {save_filepath}，fact {fact_emb.shape[0]} 条，dim {fact_emb.shape[1]}")
print("全部处理完毕")
