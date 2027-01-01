// 配置
const CONFIG = {
    API_BASE_URL: 'http://localhost:8000',
    TYPING_SPEED: 30, // 打字机效果速度
    MAX_RETRIES: 3,
    RETRY_DELAY: 1000
};

// 危机关键词（与后端保持一致，用于前端即时提示）
const CRISIS_KEYWORDS = [
    '自杀', '自残', '自伤', '不想活', '想死', '轻生', '结束生命', '伤害自己',
    '割腕', '跳楼', '安眠药', '活不下去', '没有意义', '不想活了', '去死', '解脱'
];

// 全局变量
let chatHistory = [];
let sessionId = null;
let isSending = false; // 请求进行中（防止重复发送）
let isTyping = false;  // 打字机效果进行中
let currentRequest = null;

// DOM元素
const elements = {
    chatMessages: document.getElementById('chatMessages'),
    messageInput: document.getElementById('messageInput'),
    sendButton: document.getElementById('sendButton'),
    clearButton: document.getElementById('clearButton'),
    charCount: document.getElementById('charCount'),
    statusDot: document.getElementById('statusDot'),
    statusText: document.getElementById('statusText'),
    loadingOverlay: document.getElementById('loadingOverlay'),
    errorToast: document.getElementById('errorToast'),
    errorMessage: document.getElementById('errorMessage'),
    welcomeTime: document.getElementById('welcomeTime'),
    crisisBanner: document.getElementById('crisisBanner')
};

// 初始化
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
    setupEventListeners();
    checkServerStatus();
    setWelcomeTime();
});

// 初始化应用
function initializeApp() {
    console.log('初始化深溪 Agent...');
    autoResizeTextarea();
    updateCharCount();
    checkInputState();
}

// 设置事件监听器
function setupEventListeners() {
    elements.sendButton.addEventListener('click', sendMessage);

    elements.messageInput.addEventListener('keydown', function(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    elements.messageInput.addEventListener('input', function() {
        updateCharCount();
        checkInputState();
        autoResizeTextarea();
    });

    elements.clearButton.addEventListener('click', clearChat);
    elements.errorToast.addEventListener('click', hideErrorToast);
}

// 检查服务器状态
async function checkServerStatus() {
    try {
        const response = await fetch(`${CONFIG.API_BASE_URL}/health`);
        const data = await response.json();

        if (data.status === 'healthy' && data.model_loaded) {
            updateStatus('connected', '已连接');
        } else {
            updateStatus('disconnected', '模型未加载');
        }
    } catch (error) {
        console.error('检查服务器状态失败:', error);
        updateStatus('disconnected', '连接失败');
    }
}

// 更新状态显示
function updateStatus(status, text) {
    elements.statusDot.className = `status-dot ${status}`;
    elements.statusText.textContent = text;
}

// 设置欢迎消息时间
function setWelcomeTime() {
    const now = new Date();
    const timeString = now.toLocaleTimeString('zh-CN', {
        hour: '2-digit',
        minute: '2-digit'
    });
    elements.welcomeTime.textContent = timeString;
}

// 检测危机表述
function detectCrisis(text) {
    return CRISIS_KEYWORDS.some(kw => text.includes(kw));
}

// 显示危机提示横幅
function showCrisisBanner() {
    elements.crisisBanner.hidden = false;
}

// 发送消息
async function sendMessage() {
    const message = elements.messageInput.value.trim();
    if (!message || isSending) return;

    // 前端危机提示
    if (detectCrisis(message)) {
        showCrisisBanner();
    }

    // 标记请求进行中，防止重复发送
    isSending = true;
    checkInputState();

    // 添加用户消息
    addMessage(message, 'user');

    // 清空输入框
    elements.messageInput.value = '';
    updateCharCount();
    checkInputState();
    autoResizeTextarea();

    // 显示加载动画
    showLoading();

    try {
        // 准备请求数据
        const requestData = {
            message: message,
            history: chatHistory
        };
        if (sessionId !== null) {
            requestData.session_id = sessionId;
        }

        // 发送请求
        const response = await fetch(`${CONFIG.API_BASE_URL}/chat`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(requestData)
        });

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${response.statusText}`);
        }

        const data = await response.json();

        if (data.status === 'success' || data.status === 'crisis') {
            // 记录会话 id（后端可能新建）
            if (data.session_id !== null && data.session_id !== undefined) {
                sessionId = data.session_id;
            }

            // 添加机器人回复（危机回复特殊样式）
            addMessage(data.response, 'bot', data.status === 'crisis');
            if (data.status === 'crisis') {
                showCrisisBanner();
            }

            // 更新聊天历史
            chatHistory.push(
                { role: 'user', content: message },
                { role: 'assistant', content: data.response }
            );
        } else {
            throw new Error(data.detail || '生成回复失败');
        }

    } catch (error) {
        console.error('发送消息失败:', error);
        showError(`发送失败: ${error.message}`);
        addMessage('抱歉，我遇到了一些问题，请稍后再试。', 'bot');
    } finally {
        isSending = false;
        hideLoading();
        checkInputState();
    }
}

// 添加消息到聊天界面
function addMessage(content, sender, isCrisis = false) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${sender}-message${isCrisis ? ' crisis-message' : ''}`;

    const time = new Date().toLocaleTimeString('zh-CN', {
        hour: '2-digit',
        minute: '2-digit'
    });

    if (sender === 'bot') {
        messageDiv.innerHTML = `
            <div class="message-avatar">
                <div class="mini-dog-avatar">
                    <div class="mini-dog-face">
                        <div class="mini-dog-eyes">
                            <div class="mini-eye"></div>
                            <div class="mini-eye"></div>
                        </div>
                        <div class="mini-dog-nose"></div>
                    </div>
                </div>
            </div>
            <div class="message-content">
                <div class="message-text"></div>
                <div class="message-time">${time}</div>
            </div>
        `;
    } else {
        messageDiv.innerHTML = `
            <div class="message-content">
                <div class="message-text">${escapeHtml(content)}</div>
                <div class="message-time">${time}</div>
            </div>
        `;
    }

    elements.chatMessages.appendChild(messageDiv);
    scrollToBottom();

    // 如果是机器人消息，使用打字机效果
    if (sender === 'bot') {
        const messageText = messageDiv.querySelector('.message-text');
        typeWriter(messageText, content);
    }
}

// 打字机效果
function typeWriter(element, text) {
    isTyping = true;
    let i = 0;

    function type() {
        if (i < text.length) {
            element.textContent += text.charAt(i);
            i++;
            scrollToBottom();
            setTimeout(type, CONFIG.TYPING_SPEED);
        } else {
            isTyping = false;
            checkInputState();
        }
    }

    type();
}

// 清空对话
function clearChat() {
    if (confirm('确定要清空所有对话吗？')) {
        // 保留欢迎消息
        const welcomeMessage = elements.chatMessages.querySelector('.bot-message');
        elements.chatMessages.innerHTML = '';
        elements.chatMessages.appendChild(welcomeMessage);

        // 清空聊天历史与会话
        chatHistory = [];
        sessionId = null;

        // 重置时间与横幅
        setWelcomeTime();
        elements.crisisBanner.hidden = true;

        console.log('对话已清空');
    }
}

// 显示加载动画
function showLoading() {
    elements.loadingOverlay.classList.add('show');
}

// 隐藏加载动画
function hideLoading() {
    elements.loadingOverlay.classList.remove('show');
}

// 显示错误提示
function showError(message) {
    elements.errorMessage.textContent = message;
    elements.errorToast.classList.add('show');
    setTimeout(hideErrorToast, 3000);
}

// 隐藏错误提示
function hideErrorToast() {
    elements.errorToast.classList.remove('show');
}

// 滚动到底部
function scrollToBottom() {
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
}

// 更新字符计数
function updateCharCount() {
    const length = elements.messageInput.value.length;
    elements.charCount.textContent = `${length}/1000`;
    elements.charCount.style.color = length > 900 ? '#ff6b6b' : '#999';
}

// 检查输入框状态
function checkInputState() {
    const message = elements.messageInput.value.trim();
    const isEmpty = !message;
    const isTooLong = message.length > 1000;

    elements.sendButton.disabled = isEmpty || isTooLong || isSending || isTyping;
}

// 自动调整文本框高度
function autoResizeTextarea() {
    const textarea = elements.messageInput;
    textarea.style.height = 'auto';
    textarea.style.height = Math.min(textarea.scrollHeight, 120) + 'px';
}

// HTML转义
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// 工具函数：防抖
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// 定期检查服务器状态
setInterval(checkServerStatus, 30000); // 每30秒检查一次

// 窗口大小变化时重新调整
window.addEventListener('resize', debounce(function() {
    scrollToBottom();
}, 100));

// 页面可见性变化时检查状态
document.addEventListener('visibilitychange', function() {
    if (!document.hidden) {
        checkServerStatus();
    }
});

// 错误处理
window.addEventListener('error', function(e) {
    console.error('页面错误:', e.error);
});

// 未处理的Promise拒绝
window.addEventListener('unhandledrejection', function(e) {
    console.error('未处理的Promise拒绝:', e.reason);
    showError('网络请求失败，请检查连接');
});
