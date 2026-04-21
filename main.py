from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
import httpx
import os
from dotenv import load_dotenv
import asyncio
import aiosqlite
import json
from datetime import datetime, timedelta
from collections import defaultdict
from pydantic import BaseModel

load_dotenv()

app = FastAPI()

# 全局变量
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
REF_LINK = os.getenv("REF_LINK", "{REF_LINK}")
BASE_URL = os.getenv("BASE_URL")
FEISHU_WEBHOOK_URL = os.getenv("FEISHU_WEBHOOK_URL")

# Pydantic模型
class AnalyzeRequest(BaseModel):
    project_info: str

# 速率限制
rate_limits = defaultdict(list)
RATE_LIMIT_PER_MINUTE = 10

# 速率限制检查
async def check_rate_limit(ip):
    current_time = datetime.now()
    # 清理过期的请求记录
    rate_limits[ip] = [t for t in rate_limits[ip] if (current_time - t).total_seconds() < 60]
    # 检查是否超过限制
    if len(rate_limits[ip]) >= RATE_LIMIT_PER_MINUTE:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    # 记录新请求
    rate_limits[ip].append(current_time)

# 缓存数据库
async def init_db():
    async with aiosqlite.connect("cache.db") as db:
        await db.execute('''
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                value TEXT,
                expiry INTEGER
            )
        ''')
        await db.commit()

asyncio.create_task(init_db())

# 定期抓取数据的后台任务
async def periodic_data_fetch():
    while True:
        try:
            # 抓取数据并缓存
            await get_dexscreener_data("solana")
            await get_dexscreener_data("base")
            await get_defillama_data()
            print(f"Data fetched at {datetime.now()}")
        except Exception as e:
            print(f"Error fetching data: {e}")
        # 每15-30分钟抓取一次
        await asyncio.sleep(900)  # 15分钟

# 启动定期抓取任务
asyncio.create_task(periodic_data_fetch())

async def get_cached_data(key, ttl=3600):
    async with aiosqlite.connect("cache.db") as db:
        async with db.execute('SELECT value, expiry FROM cache WHERE key = ?', (key,)) as cursor:
            row = await cursor.fetchone()
            if row:
                value, expiry = row
                if datetime.now().timestamp() < expiry:
                    return json.loads(value)
                else:
                    await db.execute('DELETE FROM cache WHERE key = ?', (key,))
                    await db.commit()
    return None

async def set_cached_data(key, value, ttl=3600):
    expiry = datetime.now().timestamp() + ttl
    async with aiosqlite.connect("cache.db") as db:
        await db.execute('''
            INSERT OR REPLACE INTO cache (key, value, expiry)
            VALUES (?, ?, ?)
        ''', (key, json.dumps(value), expiry))
        await db.commit()

# 飞书Webhook推送
async def send_feishu_webhook(report):
    if FEISHU_WEBHOOK_URL:
        payload = {
            "msg_type": "text",
            "content": {
                "text": f"今日AI空投报告已生成，请查看：{BASE_URL}/report"
            }
        }
        async with httpx.AsyncClient() as client:
            response = await client.post(FEISHU_WEBHOOK_URL, json=payload)
            return response.json()
    return None

# LLM 集成
async def get_llm_response(prompt):
    # 对prompt进行哈希，作为缓存键
    import hashlib
    prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
    cache_key = f"llm_{prompt_hash}"
    
    # 尝试从缓存获取
    cached_response = await get_cached_data(cache_key, ttl=3600*24)  # 缓存24小时
    if cached_response:
        return cached_response
    
    if GROQ_API_KEY:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "llama3-70b-8192",
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7
        }
    elif GOOGLE_API_KEY:
        url = "https://generativelanguage.googleapis.com/v1/models/gemini-1.5-flash-lite:generateContent"
        headers = {
            "Authorization": f"Bearer {GOOGLE_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "gemini-1.5-flash-lite",
            "contents": [
                {"parts": [{"text": prompt}]}
            ]
        }
    else:
        return "Error: No LLM API key configured"
    
    async with httpx.AsyncClient() as client:
        response = await client.post(url, headers=headers, json=payload)
        if GROQ_API_KEY:
            result = response.json().get("choices", [{}])[0].get("message", {}).get("content", "")
        else:
            result = response.json().get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        
        # 缓存结果
        await set_cached_data(cache_key, result, ttl=3600*24)
        return result

# 数据源集成
async def get_dexscreener_data(chain="solana"):
    cache_key = f"dexscreener_{chain}"
    cached = await get_cached_data(cache_key)
    if cached:
        return cached
    
    url = f"https://api.dexscreener.com/latest/dex/tokens/{chain}"
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        data = response.json()
        await set_cached_data(cache_key, data)
        return data

async def get_defillama_data():
    cache_key = "defillama"
    cached = await get_cached_data(cache_key)
    if cached:
        return cached
    
    url = "https://api.llama.fi/protocols"
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        data = response.json()
        await set_cached_data(cache_key, data)
        return data

async def get_coingecko_data(coin_id):
    cache_key = f"coingecko_{coin_id}"
    cached = await get_cached_data(cache_key)
    if cached:
        return cached
    
    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}"
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        data = response.json()
        await set_cached_data(cache_key, data)
        return data

# AI打分逻辑
async def calculate_airdrop_score(project):
    # 链上活力分 (40%)
    chain_activity_score = 0
    if project.get("tvl"):
        chain_activity_score += 20
    if project.get("volume"):
        chain_activity_score += 10
    if project.get("new_addresses"):
        chain_activity_score += 10
    
    # 项目潜力分 (30%)
    project_potential_score = 0
    if project.get("funding"):
        project_potential_score += 15
    if project.get("team"):
        project_potential_score += 10
    if project.get("progress"):
        project_potential_score += 5
    
    # 历史模式匹配分 (20%)
    historical_match_prompt = f"Compare this project {project.get('name', '')} with past successful airdrops like EigenLayer and Blast. Analyze the similarities in early features and potential."
    historical_match_response = await get_llm_response(historical_match_prompt)
    if "similar" in historical_match_response.lower():
        historical_match_score = 20
    else:
        historical_match_score = 10
    
    # 风险控制分 (10%)
    risk_control_score = 10
    if project.get("contract_risks"):
        risk_control_score -= 5
    if project.get("liquidity_concentration"):
        risk_control_score -= 3
    
    total_score = chain_activity_score + project_potential_score + historical_match_score + risk_control_score
    return min(total_score, 100)

async def generate_ai_insights(project):
    prompt = f"Generate 3 exclusive AI insights for the project {project.get('name', '')}. Each insight should be a natural language paragraph that sounds like an AI analyst speaking. Focus on unique aspects that other hunters might miss."
    return await get_llm_response(prompt)

async def generate_ai_summary(report):
    prompt = f"Analyze this airdrop report and provide a Wall Street-style analyst summary, highlighting the top 1 project worth All-in and explaining why. {report}"
    return await get_llm_response(prompt)

# 报告生成
async def generate_airdrop_report():
    # 获取数据
    solana_data = await get_dexscreener_data("solana")
    base_data = await get_dexscreener_data("base")
    defillama_data = await get_defillama_data()
    
    # 构建项目列表
    projects = []
    
    # 从DexScreener添加项目
    for token in solana_data.get("pairs", [])[:3]:
        project = {
            "name": token.get("baseToken", {}).get("name", "Unknown"),
            "symbol": token.get("baseToken", {}).get("symbol", "Unknown"),
            "chain": "Solana",
            "contract": token.get("baseToken", {}).get("address", "Unknown"),
            "volume": token.get("volume", {}).get("h24", 0),
            "liquidity": token.get("liquidity", {}).get("usd", 0)
        }
        projects.append(project)
    
    for token in base_data.get("pairs", [])[:2]:
        project = {
            "name": token.get("baseToken", {}).get("name", "Unknown"),
            "symbol": token.get("baseToken", {}).get("symbol", "Unknown"),
            "chain": "Base",
            "contract": token.get("baseToken", {}).get("address", "Unknown"),
            "volume": token.get("volume", {}).get("h24", 0),
            "liquidity": token.get("liquidity", {}).get("usd", 0)
        }
        projects.append(project)
    
    # 从DefiLlama添加项目
    for protocol in defillama_data[:2]:
        project = {
            "name": protocol.get("name", "Unknown"),
            "chain": protocol.get("chains", ["Unknown"])[0],
            "tvl": protocol.get("tvl", 0),
            "funding": protocol.get("funding", "Unknown"),
            "team": protocol.get("team", "Unknown")
        }
        projects.append(project)
    
    # 生成报告数据
    report_data = {
        "disclaimer": "仅供参考，非投资建议。DYOR。",
        "projects": [],
        "ai_analyst_summary": "",
        "referral_link": REF_LINK
    }
    
    # 处理每个项目
    for project in projects[:5]:
        score = await calculate_airdrop_score(project)
        stars = "★" * (score // 20)
        
        if score >= 80:
            value = "High"
            value_reason = "项目表现优异，具备高潜力"
        elif score >= 60:
            value = "Medium"
            value_reason = "项目有一定潜力，值得关注"
        else:
            value = "Low"
            value_reason = "项目潜力有限，建议谨慎"
        
        insights = await generate_ai_insights(project)
        
        project_data = {
            "name": project.get("name", "Unknown"),
            "chain": project.get("chain", "Unknown"),
            "contract": project.get("contract", "Unknown"),
            "ai_score": score,
            "stars": stars,
            "estimated_airdrop_value": value,
            "value_reason": value_reason,
            "ai_exclusive_insights": insights,
            "recommended_actions": [
                "关注项目官方社交媒体",
                "参与测试网或早期活动"
            ]
        }
        report_data["projects"].append(project_data)
    
    # 添加AI分析师总结
    summary = await generate_ai_summary(str(report_data))
    report_data["ai_analyst_summary"] = summary
    
    return report_data

# 路由
@app.get("/report")
async def get_report(request: Request):
    # 速率限制检查
    client_ip = request.client.host
    await check_rate_limit(client_ip)
    
    report = await generate_airdrop_report()
    return JSONResponse(report)

@app.post("/report")
async def post_report(request: Request):
    # 速率限制检查
    client_ip = request.client.host
    await check_rate_limit(client_ip)
    
    report = await generate_airdrop_report()
    return JSONResponse(report)

@app.post("/analyze")
async def analyze_project(request: Request, analyze_request: AnalyzeRequest):
    # 速率限制检查
    client_ip = request.client.host
    await check_rate_limit(client_ip)
    
    project_info = analyze_request.project_info
    
    # 构建项目数据
    project = {
        "name": project_info,
        "chain": "Unknown",
        "contract": project_info
    }
    
    # 计算得分
    score = await calculate_airdrop_score(project)
    stars = "★" * (score // 20)
    
    if score >= 80:
        value = "High"
        value_reason = "项目表现优异，具备高潜力"
    elif score >= 60:
        value = "Medium"
        value_reason = "项目有一定潜力，值得关注"
    else:
        value = "Low"
        value_reason = "项目潜力有限，建议谨慎"
    
    # 生成洞察
    insights = await generate_ai_insights(project)
    
    # 构建分析结果
    analysis_result = {
        "disclaimer": "仅供参考，非投资建议。DYOR。",
        "project_info": project_info,
        "ai_score": score,
        "stars": stars,
        "estimated_airdrop_value": value,
        "value_reason": value_reason,
        "ai_exclusive_insights": insights,
        "recommended_actions": [
            "关注项目官方社交媒体",
            "参与测试网或早期活动"
        ],
        "referral_link": REF_LINK
    }
    
    return JSONResponse(analysis_result)

@app.get("/cron_daily")
async def cron_daily(request: Request):
    # 速率限制检查
    client_ip = request.client.host
    await check_rate_limit(client_ip)
    
    # 生成报告
    report = await generate_airdrop_report()
    
    # 推送到飞书Webhook
    if FEISHU_WEBHOOK_URL:
        await send_feishu_webhook(report)
    
    return JSONResponse({
        "status": "ok",
        "message": "Report generated",
        "report": report
    })

@app.get("/")
async def root(request: Request):
    # 速率限制检查
    client_ip = request.client.host
    await check_rate_limit(client_ip)
    
    return {"message": "AI Airdrop Hunter API is running"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
