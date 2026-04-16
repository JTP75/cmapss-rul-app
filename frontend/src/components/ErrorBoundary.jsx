import { Component } from 'react';

export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div style={{
          padding: '2rem',
          color: '#e94560',
          background: '#0d1b2a',
          borderRadius: 8,
          border: '1px solid #1e3a5f',
          margin: '2rem',
          fontFamily: 'monospace',
          fontSize: '0.85rem',
        }}>
          <div style={{ fontWeight: 600, marginBottom: '0.5rem', fontSize: '1rem' }}>
            something went wrong rendering this page
          </div>
          <div style={{ color: '#a0a8b8' }}>{this.state.error.message}</div>
          <button
            onClick={() => this.setState({ error: null })}
            style={{
              marginTop: '1rem',
              padding: '0.4rem 1rem',
              background: '#0f3460',
              border: '1px solid #3b82f6',
              borderRadius: 6,
              color: '#e0e6f0',
              cursor: 'pointer',
              fontSize: '0.8rem',
            }}
          >
            try again
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
