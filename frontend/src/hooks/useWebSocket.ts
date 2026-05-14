import { useState, useCallback, useRef, useEffect } from 'react';
import type { RecognitionResult } from '../types';

interface UseWebSocketReturn {
  isConnected: boolean;
  result: RecognitionResult | null;
  connect: () => void;
  disconnect: () => void;
  sendFrame: (base64Data: string) => void;
  sendReset: () => void;
  sendAccept: (text: string) => void;
}

const defaultResult: RecognitionResult = {
  type: 'result',
  text: '',
  suggestions: [],
  confidence: 0,
  is_speaking: false,
  emotion: 'neutral',
  motion_level: 0,
  buffer_fill: 0,
  fps: 0,
  lip_detected: false,
  lip_bbox: null,
};

export function useWebSocket(): UseWebSocketReturn {
  const [isConnected, setIsConnected] = useState(false);
  const [result, setResult] = useState<RecognitionResult | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<ReturnType<typeof setTimeout>>(undefined);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws/speech`;

    const ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      setIsConnected(true);
      setResult(defaultResult);
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'result') {
          setResult(data as RecognitionResult);
        }
      } catch {
        // ignore parse errors
      }
    };

    ws.onclose = () => {
      setIsConnected(false);
      // Auto-reconnect after 3 seconds
      reconnectTimeoutRef.current = setTimeout(() => {
        connect();
      }, 3000);
    };

    ws.onerror = () => {
      ws.close();
    };

    wsRef.current = ws;
  }, []);

  const disconnect = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
    }
    wsRef.current?.close();
    wsRef.current = null;
    setIsConnected(false);
  }, []);

  const sendFrame = useCallback((base64Data: string) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({ type: 'frame', data: base64Data })
      );
    }
  }, []);

  const sendReset = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'reset' }));
    }
    setResult(defaultResult);
  }, []);

  const sendAccept = useCallback((text: string) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'accept', text }));
    }
  }, []);

  useEffect(() => {
    return () => {
      disconnect();
    };
  }, [disconnect]);

  return { isConnected, result, connect, disconnect, sendFrame, sendReset, sendAccept };
}
