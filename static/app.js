let socket = null;
let currentFeedback = null;
let currentLanguage = 'en';
let activeBubble = null;

// Robust token/formatting cleaner — catches ##END, ##END##, ## FOLLOWUP ##, etc.
// Also strips LaTeX math delimiters and markdown formatting
function cleanDisplayText(text) {
    return text
        // Control tokens: all variations with/without trailing ##
        .replace(/#{1,2}\s*(?:ADVANCE|FOLLOWUP|FOLLOW[\s_-]*UP|END)\s*#{0,2}/gi, '')
        // LaTeX math: $O(n \log n)$ → O(n \log n)
        .replace(/\$\$?(.+?)\$\$?/g, '$1')
        // LaTeX commands: \log → log
        .replace(/\\(log|text|mathrm|mathbf|frac|sqrt)/g, '$1')
        // Markdown: bold, italic, code
        .replace(/\*\*/g, '').replace(/\*/g, '').replace(/`/g, '')
        // Collapse whitespace
        .replace(/\s+/g, ' ')
        .trim();
}

// DOM Elements
const startBtn = document.getElementById('start-btn');
const restartBtn = document.getElementById('restart-btn');
const micBtn = document.getElementById('mic-btn');
const downloadBtn = document.getElementById('download-report-btn');

const languageSelect = document.getElementById('language');
const ttsProviderSelect = document.getElementById('tts-provider');
const sttModelSelect = document.getElementById('stt-model');

const landingState = document.getElementById('landing-state');
const interviewState = document.getElementById('interview-state');
const feedbackState = document.getElementById('feedback-state');

const questionFeed = document.getElementById('question-feed');
const visualizerWidget = document.getElementById('visualizer-widget');
const statusHeader = document.getElementById('status-text-header');
const statusSubtext = document.getElementById('status-subtext');

const progressText = document.getElementById('progress-text');
const progressPercent = document.getElementById('progress-percent');
const progressBarFill = document.getElementById('progress-bar-fill');

const feedbackScore = document.getElementById('feedback-score');
const feedbackStrengths = document.getElementById('feedback-strengths');
const feedbackGaps = document.getElementById('feedback-gaps');
const feedbackQuestionsList = document.getElementById('feedback-questions-list');

// State Manager
let appState = 'idle'; // 'idle', 'initializing', 'speaking', 'listening', 'thinking', 'done'
let conversationMode = 'Auto (Hands-free)';

// Initialize Events
startBtn.addEventListener('click', startInterview);
restartBtn.addEventListener('click', restartInterview);
micBtn.addEventListener('click', handleMicClick);
downloadBtn.addEventListener('click', downloadFeedbackReport);

// Update mode settings visibility or defaults if needed
document.querySelectorAll('input[name="conv-mode"]').forEach(radio => {
    radio.addEventListener('change', (e) => {
        conversationMode = e.target.value;
    });
});

function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;
    
    socket = new WebSocket(wsUrl);
    
    socket.onopen = () => {
        console.log('[WS] Connected');
        // Send start command
        const payload = {
            type: 'start',
            language: languageSelect.value,
            tts_provider: ttsProviderSelect.value,
            stt_model: sttModelSelect.value,
            conversation_mode: conversationMode
        };
        socket.send(JSON.stringify(payload));
    };
    
    socket.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        console.log('[WS] Received:', msg);
        
        switch (msg.type) {
            case 'status':
                updateUIState(msg.status, msg.subtext, msg.text);
                break;
            case 'chat_update':
                appendQuestion(msg.role, msg.content);
                break;
            case 'chat_chunk':
                appendChatChunk(msg.text);
                break;
            case 'progress':
                updateProgress(msg.current, msg.total);
                break;
            case 'feedback':
                showFeedback(msg.feedback);
                break;
            case 'error':
                alert(`Error: ${msg.message}`);
                updateUIState('idle', msg.message);
                break;
        }
    };
    
    socket.onclose = () => {
        console.log('[WS] Disconnected');
        if (appState !== 'done' && appState !== 'idle') {
            updateUIState('idle', 'Connection lost. Please restart.');
        }
    };
    
    socket.onerror = (error) => {
        console.error('[WS] Error:', error);
    };
}

function startInterview() {
    startBtn.disabled = true;
    languageSelect.disabled = true;
    ttsProviderSelect.disabled = true;
    sttModelSelect.disabled = true;
    document.querySelectorAll('input[name="conv-mode"]').forEach(r => r.disabled = true);
    
    // Switch state panels
    landingState.classList.remove('active');
    feedbackState.classList.remove('active');
    interviewState.classList.add('active');
    
    // Clear feed
    questionFeed.innerHTML = '';
    
    // Connect
    connectWebSocket();
}

function restartInterview() {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.close();
    }
    
    // Reset selections
    startBtn.disabled = false;
    languageSelect.disabled = false;
    ttsProviderSelect.disabled = false;
    sttModelSelect.disabled = false;
    document.querySelectorAll('input[name="conv-mode"]').forEach(r => r.disabled = false);
    
    restartBtn.classList.add('hidden');
    startBtn.classList.remove('hidden');
    
    // Switch state panels
    landingState.classList.add('active');
    feedbackState.classList.remove('active');
    interviewState.classList.remove('active');
    
    updateUIState('idle', 'Configure settings and click start.');
    updateProgress(0, 1);
}

function handleMicClick() {
    if (appState === 'speaking') {
        // Send interrupt signal
        console.log('[UI] Sending interrupt signal');
        socket.send(JSON.stringify({ type: 'interrupt' }));
    } else if (appState === 'listening' && conversationMode === 'Manual (Push-to-talk)') {
        // In manual mode, we click once to stop or it auto-stops with VAD.
        // Actually, Python VAD is blocking. We can let Python VAD handle silence naturally.
    } else if (appState === 'awaiting_speech' && conversationMode === 'Manual (Push-to-talk)') {
        // In Manual mode, user clicks the mic to start speaking/recording
        console.log('[UI] Sending speak trigger');
        socket.send(JSON.stringify({ type: 'speak' }));
    }
}

function updateUIState(state, subtext = '', detailText = '') {
    appState = state;
    
    if (state !== 'speaking') {
        activeBubble = null;
    }
    
    // Remove all state classes from visualizer widget
    visualizerWidget.className = 'visualizer-container ' + state;
    
    // Reset mic button defaults
    micBtn.disabled = true;
    
    switch (state) {
        case 'idle':
            statusHeader.innerHTML = '● READY';
            statusSubtext.innerHTML = subtext || 'Configure settings in the sidebar.';
            break;
            
        case 'initializing':
            statusHeader.innerHTML = '⚙ INITIALIZING...';
            statusSubtext.innerHTML = subtext || 'Loading models...';
            break;
            
        case 'listening':
            statusHeader.innerHTML = '🎙 LISTENING...';
            statusSubtext.innerHTML = subtext || 'Speak now, then pause.';
            micBtn.disabled = false;
            break;
            
        case 'awaiting_speech':
            // Specific state for manual mode where we are waiting for user to click mic
            visualizerWidget.className = 'visualizer-container idle';
            statusHeader.innerHTML = '● READY TO RECORD';
            statusSubtext.innerHTML = 'Click the microphone button and start speaking.';
            micBtn.disabled = false;
            break;
            
        case 'thinking':
            statusHeader.innerHTML = '🤔 THINKING...';
            statusSubtext.innerHTML = subtext || 'Analyzing response...';
            break;
            
        case 'speaking':
            statusHeader.innerHTML = '🤖 SPEAKING...';
            statusSubtext.innerHTML = subtext || 'The interviewer is responding...';
            // Enable mic button for interruption
            micBtn.disabled = false;
            break;
    }
}

function appendQuestion(role, content) {
    // Requirements: "only show the agents question not my answer in the ui"
    if (role !== 'assistant') return;
    
    // Remove control tokens, LaTeX, and markdown from display
    let cleanedText = cleanDisplayText(content);
        
    if (!cleanedText) return;
    
    const bubble = document.createElement('div');
    bubble.className = 'chat-bubble assistant';
    
    bubble.innerHTML = `
        <div class="avatar">🤖</div>
        <div class="bubble-content">${cleanedText}</div>
    `;
    
    questionFeed.appendChild(bubble);
    
    // Scroll chat container to bottom
    const chatContainer = document.querySelector('.chat-container');
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function updateProgress(current, total) {
    const percentage = total > 0 ? Math.round((current / total) * 100) : 0;
    progressText.innerText = `Question ${current} of ${total}`;
    progressPercent.innerText = `${percentage}%`;
    progressBarFill.style.width = `${percentage}%`;
}

function showFeedback(feedback) {
    currentFeedback = feedback;
    appState = 'done';
    
    // Hide interview state, show feedback state
    interviewState.classList.remove('active');
    feedbackState.classList.add('active');
    
    // Show restart button
    startBtn.classList.add('hidden');
    restartBtn.classList.remove('hidden');
    restartBtn.disabled = false;
    
    // Populate score
    feedbackScore.innerText = `${feedback.overall_score || 0}/100`;
    
    // Populate strengths
    feedbackStrengths.innerHTML = '';
    const strengths = feedback.strengths || [];
    strengths.forEach(s => {
        const li = document.createElement('li');
        li.innerText = s;
        feedbackStrengths.appendChild(li);
    });
    
    // Populate gaps
    feedbackGaps.innerHTML = '';
    const gaps = feedback.improvements || [];
    gaps.forEach(g => {
        const li = document.createElement('li');
        li.innerText = g;
        feedbackGaps.appendChild(li);
    });
    
    // Populate detailed questions list
    feedbackQuestionsList.innerHTML = '';
    const questions = feedback.per_question || [];
    questions.forEach(q => {
        const div = document.createElement('div');
        div.className = 'question-review-item';
        div.style.marginBottom = '20px';
        div.style.borderBottom = '1px solid #222';
        div.style.paddingBottom = '15px';
        
        div.innerHTML = `
            <div class="review-q" style="font-weight: 600; font-size: 1rem; color: #fff; display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span>Q: ${q.question || 'Question'}</span>
                <span style="font-size: 0.85rem; color: #a0a0ab; border: 1px solid #444; padding: 2px 8px; border-radius: 12px; background: #111; flex-shrink: 0; margin-left: 10px;">Score: ${q.score || 0}/5</span>
            </div>
            <div class="review-feedback" style="font-size: 0.88rem; display: flex; flex-direction: column; gap: 6px;">
                <div><strong style="color: #4facfe;">✓ What was good:</strong> <span style="color: #a0a0ab;">${q.what_was_good || 'N/A'}</span></div>
                <div><strong style="color: #ef4444;">✗ What was missing:</strong> <span style="color: #a0a0ab;">${q.what_was_missing || 'N/A'}</span></div>
                <div><strong style="color: #ffffff;">💡 Tip:</strong> <span style="color: #a0a0ab;">${q.tip || 'N/A'}</span></div>
            </div>
        `;
        feedbackQuestionsList.appendChild(div);
    });
}

function downloadFeedbackReport() {
    if (!currentFeedback) return;
    
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(currentFeedback, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", `mock_interview_report_${new Date().toISOString().slice(0,10)}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
}

function appendChatChunk(text) {
    let cleanedText = cleanDisplayText(text);
        
    if (!cleanedText) return;
    
    if (!activeBubble) {
        activeBubble = document.createElement('div');
        activeBubble.className = 'chat-bubble assistant';
        activeBubble.innerHTML = `
            <div class="avatar">🤖</div>
            <div class="bubble-content"></div>
        `;
        questionFeed.appendChild(activeBubble);
    }
    
    const contentDiv = activeBubble.querySelector('.bubble-content');
    if (contentDiv.innerText) {
        contentDiv.innerText += ' ' + cleanedText;
    } else {
        contentDiv.innerText = cleanedText;
    }
    
    // Scroll chat container to bottom
    const chatContainer = document.querySelector('.chat-container');
    chatContainer.scrollTop = chatContainer.scrollHeight;
}
