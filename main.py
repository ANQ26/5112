from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from loguru import logger

from config import settings
from app.api import router as api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"正在启动 {settings.PROJECT_NAME} v{settings.VERSION}")
    logger.info(f"API前缀: {settings.API_PREFIX}")
    
    yield
    
    logger.info("正在关闭应用...")
    logger.info("应用已安全关闭")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=settings.DESCRIPTION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_PREFIX)


@app.get("/", response_class=HTMLResponse)
async def root():
    html_content = """
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>智能健康管理系统 - 小安</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 20px;
            }
            
            .container {
                background: white;
                border-radius: 24px;
                box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
                max-width: 800px;
                width: 100%;
                padding: 40px;
                text-align: center;
            }
            
            .logo {
                width: 100px;
                height: 100px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                border-radius: 50%;
                margin: 0 auto 30px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 48px;
                color: white;
                animation: pulse 2s infinite;
            }
            
            @keyframes pulse {
                0%, 100% { transform: scale(1); }
                50% { transform: scale(1.05); }
            }
            
            h1 {
                color: #333;
                font-size: 32px;
                margin-bottom: 10px;
                font-weight: 600;
            }
            
            .subtitle {
                color: #666;
                font-size: 16px;
                margin-bottom: 40px;
            }
            
            .companion-info {
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                border-radius: 16px;
                padding: 30px;
                margin-bottom: 30px;
                text-align: left;
            }
            
            .companion-info h2 {
                color: #667eea;
                font-size: 24px;
                margin-bottom: 15px;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            
            .companion-info h2::before {
                content: "🤖";
                font-size: 28px;
            }
            
            .companion-info p {
                color: #555;
                line-height: 1.8;
                margin-bottom: 15px;
            }
            
            .features {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin-bottom: 30px;
            }
            
            .feature-card {
                background: #f8f9ff;
                border-radius: 12px;
                padding: 20px;
                text-align: left;
                border: 2px solid transparent;
                transition: all 0.3s ease;
            }
            
            .feature-card:hover {
                border-color: #667eea;
                transform: translateY(-5px);
                box-shadow: 0 10px 30px rgba(102, 126, 234, 0.2);
            }
            
            .feature-card .icon {
                font-size: 32px;
                margin-bottom: 10px;
            }
            
            .feature-card h3 {
                color: #333;
                font-size: 16px;
                margin-bottom: 8px;
                font-weight: 600;
            }
            
            .feature-card p {
                color: #666;
                font-size: 14px;
                line-height: 1.5;
            }
            
            .api-info {
                background: #f0f0f0;
                border-radius: 12px;
                padding: 20px;
                text-align: left;
            }
            
            .api-info h3 {
                color: #333;
                font-size: 18px;
                margin-bottom: 15px;
                display: flex;
                align-items: center;
                gap: 8px;
            }
            
            .api-info h3::before {
                content: "🔌";
            }
            
            .api-endpoints {
                display: flex;
                flex-wrap: wrap;
                gap: 10px;
            }
            
            .api-tag {
                background: white;
                color: #667eea;
                padding: 6px 12px;
                border-radius: 6px;
                font-size: 13px;
                font-family: monospace;
            }
            
            .footer {
                margin-top: 30px;
                padding-top: 20px;
                border-top: 1px solid #eee;
                color: #999;
                font-size: 14px;
            }
            
            .status-dot {
                display: inline-block;
                width: 10px;
                height: 10px;
                background: #4ade80;
                border-radius: 50%;
                margin-right: 8px;
                animation: blink 1.5s infinite;
            }
            
            @keyframes blink {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.5; }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="logo">
                👨‍⚕️
            </div>
            
            <h1>智能健康管理系统</h1>
            <p class="subtitle">融合计算机视觉与生成式AI的个性化健康管理平台</p>
            
            <div class="companion-info">
                <h2>你的数字伴侣：小安</h2>
                <p>
                    你好！我是 <strong>小安</strong>，你的个性化健康管理数字伴侣。
                    我会通过计算机视觉实时捕捉你的运动姿态和饮食图像，
                    结合可穿戴设备的生理数据，深度理解你的情绪波动和生理状态。
                </p>
                <p>
                    我的目标不仅是监测数据，更是成为一个真正关心你的朋友。
                    我会以温暖、有同理心的方式，为你提供个性化的健康建议和心理疏导，
                    实现从"数据监测"到"主动关怀"的智能化跃迁。
                </p>
                <p style="margin-bottom: 0;">
                    <span class="status-dot"></span>
                    <strong>小安已就绪，随时准备为你服务</strong>
                </p>
            </div>
            
            <div class="features">
                <div class="feature-card">
                    <div class="icon">🏃</div>
                    <h3>运动姿态分析</h3>
                    <p>基于MediaPipe实时捕捉和分析你的运动姿态，识别活动类型和卡路里消耗</p>
                </div>
                
                <div class="feature-card">
                    <div class="icon">🍎</div>
                    <h3>饮食图像识别</h3>
                    <p>使用YOLOv8识别食物种类，估算热量和营养成分，提供健康饮食建议</p>
                </div>
                
                <div class="feature-card">
                    <div class="icon">❤️</div>
                    <h3>生理数据监测</h3>
                    <p>模拟可穿戴设备数据，监测心率、血氧、压力水平等关键健康指标</p>
                </div>
                
                <div class="feature-card">
                    <div class="icon">😊</div>
                    <h3>情绪识别分析</h3>
                    <p>结合面部表情和生理数据，敏锐感知你的情绪波动和心理状态</p>
                </div>
                
                <div class="feature-card">
                    <div class="icon">🤖</div>
                    <h3>多模态AI分析</h3>
                    <p>通过微调后的大模型进行深度语义分析，生成个性化健康报告</p>
                </div>
                
                <div class="feature-card">
                    <div class="icon">💬</div>
                    <h3>拟人化交互</h3>
                    <p>以温暖有同理心的方式与你交流，提供情感支持和心理疏导</p>
                </div>
            </div>
            
            <div class="api-info">
                <h3>API 服务</h3>
                <div class="api-endpoints">
                    <span class="api-tag">GET /health</span>
                    <span class="api-tag">POST /api/v1/companion/interact</span>
                    <span class="api-tag">POST /api/v1/companion/chat</span>
                    <span class="api-tag">POST /api/v1/companion/analyze-image</span>
                    <span class="api-tag">GET /api/v1/companion/health-report</span>
                    <span class="api-tag">GET /docs</span>
                </div>
            </div>
            
            <div class="footer">
                <p>🚀 访问 <a href="/docs" style="color: #667eea; text-decoration: none;">/docs</a> 查看完整的 API 文档</p>
                <p style="margin-top: 10px;">智能健康管理系统 v1.0.0 | 小安时刻陪伴你</p>
            </div>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "timestamp": __import__("datetime").datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"启动服务器: http://localhost:8000")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        log_level="info"
    )
