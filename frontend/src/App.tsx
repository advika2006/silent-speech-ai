import { useState, useCallback, useRef, useEffect } from 'react';
import { WebcamView } from './components/WebcamView';
import { RecognitionPanel } from './components/RecognitionPanel';
import { SuggestionPanel } from './components/SuggestionPanel';
import { EmergencyPanel } from './components/EmergencyPanel';
import { StatusBar } from './components/StatusBar';
import { TranscriptHistory } from './components/TranscriptHistory';
import { SettingsPanel } from './components/SettingsPanel';
import { useWebSocket } from './hooks/useWebSocket';
import { useCamera } from './hooks/useCamera';
import type { AppSettings } from './types';

interface TranscriptEntry {
  text: string;
  timestamp: string;
  confidence: number;
}

const defaultSettings: AppSettings = {
  theme: 'dark',
  fontSize: 'normal',
  showConfidence: true,
  showFPS: true,
  enableSound: false,
  enableEmergencyMode: true,
  language: 'en',
};

function App() {
  const { isConnected, result, connect, disconnect, sendFrame, sendReset, sendAccept } =
    useWebSocket();
  const { isStreaming, videoRef, canvasRef, startCamera, stopCamera, captureFrame } =
    useCamera();

  const [isRunning, setIsRunning] = useState(false);
  const [settings, setSettings] = useState<AppSettings>(defaultSettings);
  const [showSettings, setShowSettings] = useState(false);
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const [acceptedText, setAcceptedText] = useState('');
  const frameIntervalRef = useRef<ReturnType<typeof setInterval>>(undefined);
  const lastTextRef = useRef('');

  // Start/stop the full pipeline
  const handleStart = useCallback(async () => {
    await startCamera();
    connect();
    setIsRunning(true);
  }, [startCamera, connect]);

  const handleStop = useCallback(() => {
    if (frameIntervalRef.current) {
      clearInterval(frameIntervalRef.current);
    }
    stopCamera();
    disconnect();
    setIsRunning(false);
  }, [stopCamera, disconnect]);

  // Send frames to backend at ~15 FPS
  useEffect(() => {
    if (!isRunning || !isConnected || !isStreaming) {
      if (frameIntervalRef.current) {
        clearInterval(frameIntervalRef.current);
      }
      return;
    }

    frameIntervalRef.current = setInterval(() => {
      const frame = captureFrame();
      if (frame) {
        sendFrame(frame);
      }
    }, 66); // ~15 FPS

    return () => {
      if (frameIntervalRef.current) {
        clearInterval(frameIntervalRef.current);
      }
    };
  }, [isRunning, isConnected, isStreaming, captureFrame, sendFrame]);

  // Track recognized text changes for transcript
  useEffect(() => {
    if (result?.text && result.text !== lastTextRef.current && result.confidence > 0.5) {
      lastTextRef.current = result.text;
    }
  }, [result]);

  const handleAcceptSuggestion = useCallback(
    (suggestion: string) => {
      sendAccept(suggestion);
      setAcceptedText(suggestion);

      setTranscript((prev) => [
        {
          text: suggestion,
          timestamp: new Date().toLocaleTimeString(),
          confidence: result?.confidence || 0,
        },
        ...prev,
      ]);

      // Text-to-speech
      if (settings.enableSound && 'speechSynthesis' in window) {
        const utterance = new SpeechSynthesisUtterance(suggestion);
        utterance.rate = 0.9;
        speechSynthesis.speak(utterance);
      }
    },
    [sendAccept, result, settings.enableSound]
  );

  const handleEmergencyPhrase = useCallback(
    (text: string) => {
      setAcceptedText(text);
      setTranscript((prev) => [
        { text, timestamp: new Date().toLocaleTimeString(), confidence: 1.0 },
        ...prev,
      ]);

      if (settings.enableSound && 'speechSynthesis' in window) {
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.rate = 0.9;
        utterance.volume = 1;
        speechSynthesis.speak(utterance);
      }
    },
    [settings.enableSound]
  );

  const handleSpeak = useCallback((text: string) => {
    if ('speechSynthesis' in window) {
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 0.9;
      speechSynthesis.speak(utterance);
    }
  }, []);

  const handleReset = useCallback(() => {
    sendReset();
    setAcceptedText('');
    lastTextRef.current = '';
  }, [sendReset]);

  const bgClass = settings.theme === 'dark' ? 'bg-gray-950 text-white' : 'bg-gray-50 text-gray-900';

  return (
    <div className={`min-h-screen ${bgClass}`}>
      {/* Header */}
      <header className="border-b border-gray-800/50 bg-gray-900/80 backdrop-blur-md sticky top-0 z-40">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 bg-gradient-to-br from-indigo-500 to-cyan-500 rounded-lg flex items-center justify-center">
              <svg className="w-5 h-5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z" />
              </svg>
            </div>
            <div>
              <h1 className="text-lg font-bold text-white">Silent Speech AI</h1>
              <p className="text-xs text-gray-500">Real-time Lip Reading Recognition</p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <StatusBar
              fps={result?.fps || 0}
              motionLevel={result?.motion_level || 0}
              bufferFill={result?.buffer_fill || 0}
              isConnected={isConnected}
              showFPS={settings.showFPS}
            />

            <button
              onClick={() => setShowSettings(true)}
              className="p-2 hover:bg-gray-700 rounded-lg transition-colors"
            >
              <svg className="w-5 h-5 text-gray-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.066 2.573c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.573 1.066c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.066-2.573c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
              </svg>
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 py-6">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left Column - Camera Feed */}
          <div className="lg:col-span-2 space-y-4">
            <WebcamView
              videoRef={videoRef}
              canvasRef={canvasRef}
              isStreaming={isStreaming}
              lipDetected={result?.lip_detected || false}
              lipBbox={result?.lip_bbox || null}
              isSpeaking={result?.is_speaking || false}
            />

            {/* Controls */}
            <div className="flex items-center gap-3">
              {!isRunning ? (
                <button
                  onClick={handleStart}
                  className="flex-1 py-3 bg-gradient-to-r from-indigo-600 to-cyan-600 
                             hover:from-indigo-500 hover:to-cyan-500 text-white font-medium 
                             rounded-xl transition-all shadow-lg shadow-indigo-500/20 
                             flex items-center justify-center gap-2"
                >
                  <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                      d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
                  </svg>
                  Start Camera
                </button>
              ) : (
                <button
                  onClick={handleStop}
                  className="flex-1 py-3 bg-red-600 hover:bg-red-500 text-white font-medium 
                             rounded-xl transition-all flex items-center justify-center gap-2"
                >
                  <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 10a1 1 0 011-1h4a1 1 0 011 1v4a1 1 0 01-1 1h-4a1 1 0 01-1-1v-4z" />
                  </svg>
                  Stop Camera
                </button>
              )}

              <button
                onClick={handleReset}
                className="px-4 py-3 bg-gray-700 hover:bg-gray-600 text-gray-300 
                           font-medium rounded-xl transition-colors"
              >
                Reset
              </button>
            </div>

            {/* Recognized text display */}
            <RecognitionPanel
              text={acceptedText || result?.text || ''}
              confidence={result?.confidence || 0}
              isSpeaking={result?.is_speaking || false}
              fontSize={settings.fontSize}
            />
          </div>

          {/* Right Column - Suggestions & Tools */}
          <div className="space-y-4">
            {/* Sentence suggestions */}
            <SuggestionPanel
              suggestions={result?.suggestions || []}
              onAccept={handleAcceptSuggestion}
            />

            {/* Emergency phrases */}
            {settings.enableEmergencyMode && (
              <EmergencyPanel onSelect={handleEmergencyPhrase} />
            )}

            {/* Transcript history */}
            <TranscriptHistory
              entries={transcript}
              onSpeak={handleSpeak}
              onClear={() => setTranscript([])}
            />

            {/* Accepted text with TTS */}
            {acceptedText && (
              <div className="bg-gradient-to-r from-indigo-500/10 to-cyan-500/10 rounded-2xl p-5 border border-indigo-500/20">
                <h3 className="text-gray-400 text-sm font-medium uppercase tracking-wider mb-2">
                  Final Output
                </h3>
                <p className="text-white text-lg font-medium">{acceptedText}</p>
                <button
                  onClick={() => handleSpeak(acceptedText)}
                  className="mt-3 flex items-center gap-2 px-4 py-2 bg-indigo-600 hover:bg-indigo-500 
                             text-white text-sm font-medium rounded-lg transition-colors"
                >
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                      d="M15.536 8.464a5 5 0 010 7.072m2.828-9.9a9 9 0 010 12.728M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" />
                  </svg>
                  Speak Aloud
                </button>
              </div>
            )}
          </div>
        </div>
      </main>

      {/* Settings modal */}
      <SettingsPanel
        settings={settings}
        onUpdate={setSettings}
        isOpen={showSettings}
        onClose={() => setShowSettings(false)}
      />
    </div>
  );
}

export default App;
